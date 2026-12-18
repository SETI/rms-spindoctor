"""The shadows between a ring system and the planet it circles, lit by the scene's Sun.

The planet's shadow on the rings and the rings' shadow on the planet are cast in three
dimensions, in the ring frame: the planet sits at the origin, its equator in the ring
plane, and the axes are the direction of the ascending node, the direction 90 degrees
of longitude past it, and the ring pole.  The functions here work on points in that
frame, in any one unit of length, so none of them depends on how the frame is projected
onto the image.  The renderer supplies the points: the ring-plane radius and longitude
of each pixel, and the planet's surface point under each pixel.

The camera frame is ``(p, q, w)``: ``p`` along ``+u``, ``q`` along ``-v`` (up the
image), and ``w`` toward the observer.  The ring pole is on the observer's side when the
opening angle toward the observer is positive, and the ascending node lies at the sky
position angle ``node_deg``, counted from ``+u`` toward ``-v``, as
:func:`~spindoctor.sim.shared.ring_projection.ring_plane_from_sky` counts it.

The Sun is far enough away that its rays are parallel, in the ring frame as in the
camera frame, so the planet's shadow and the rays that cross the rings depend on the
view only through where each pixel's line of sight meets the ring plane and the planet.
A perspective view draws the rings along lines of sight from the camera, so the ring-plane
point of a pixel is found along that line.  The body renderer draws the planet in the view
given by the scene's camera projection, in perspective or orthographically about its center,
so its surface point under a pixel is found along the line drawn in that view.  The shadow
then falls on the surface that is drawn.

**The planet's shadow on the rings.**  The planet, an oblate spheroid whose pole is the
ring pole, blocks sunlight in an elliptic cylinder that runs away from the Sun.  Write a
ring-plane point as ``a`` along the Sun's ring longitude and ``b`` across it.  The point is
in shadow when ``a < 0`` and ``b**2 + (1 - k) * a**2 < Re**2``, where ``Re`` is the
equatorial radius, ``Rp`` the polar radius, ``B`` the Sun's elevation above the ring
plane, and ``1 - k = sin(B)**2 (Re/Rp)**2 / (cos(B)**2 + sin(B)**2 (Re/Rp)**2)``.  For a
sphere ``1 - k`` is ``sin(B)**2``, and at ``B = 0`` the shadow is the strip
``|b| < Re``, whose half-width in longitude at radius ``r`` is ``asin(Re / r)``.  A
pixel that the shadow's boundary cuts through is lit by the fraction of it outside the
shadow, from its signed distance to the boundary in pixels.

**Rings seen edge-on.**  A ring system whose projected minor axis is under
:data:`_SLIVER_PX` render pixels lies in a sliver of each pixel that holds it.  The pixel spans
thousands of ring-plane pixels across the ring, so the radial footprint and the few samples of
:func:`ring_lit_share` put the sliver's light, and the shadow on it, at places that follow the
pixel grid and not the ring.  :func:`sliver_pixels` integrates such a pixel over a lattice of
points in the band about the line of nodes, each with its own optical depth, viewing cosine,
and shadow.

**The rings' shadow on the planet.**  A point on the planet that faces the Sun from the
far side of the ring plane receives the sunlight that crosses the rings, attenuated by
``exp(-tau / mu0)``, where ``tau`` is the optical depth where the ray to the Sun crosses
the ring plane and ``mu0`` is the absolute sine of the Sun's elevation.  A pixel whose
ray crossing spans a ring boundary averages the attenuation over its radial footprint,
split at each boundary, so a pixel 30% behind an opaque ringlet keeps 70% of its light.
The optical depth is the rings' own, propeller lobes included, and the rings lie in the
ring plane: the height of an inclination mode is left out of the ray's crossing.
"""

import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

import numpy as np

from spindoctor.sim.render.bodies.photometry import SurfaceReflectance
from spindoctor.sim.render.rings.clutter import propeller_tau_factor
from spindoctor.sim.render.rings.footprint import (
    PlacedFeature,
    accumulate_feature,
    wave_with_shared_troughs,
)
from spindoctor.sim.render.rings.photometry import ring_multiple_scattering, ring_reflection_factor
from spindoctor.sim.render.rings.profiles import (
    feature_boundaries,
    feature_breakpoint_radii,
    feature_tau,
)
from spindoctor.sim.render.rings.sliver_rows import CircleArms, sliver_rows
from spindoctor.sim.render.stages import RenderGrid
from spindoctor.sim.scene.truth_ring import RingMoonlet
from spindoctor.sim.shared.body_view import BodyView, view_axes
from spindoctor.sim.shared.lighting import illumination_vector
from spindoctor.sim.shared.ring_projection import (
    RingProjection,
    ring_camera_axes,
    ring_los_depth,
    ring_plane_from_sky,
    ring_sight_rays,
    ring_sky_from_plane,
    ring_view_axes,
    ring_view_cosine,
)
from spindoctor.support.constants import PIXEL_CENTER_TO_CORNER_PX
from spindoctor.support.stable_math import stable_hypot
from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType, NDArrayIntType

__all__ = [
    'PlanetshineAt',
    'RingFrame',
    'RingPlanet',
    'RingShadowCaster',
    'RingSun',
    'RingTauField',
    'SliverPixels',
    'Spheroid',
    'footprint_sun_transmission',
    'planet_shadow_function',
    'planet_shadow_lit_fraction',
    'planet_view_projection',
    'ring_frame',
    'ring_lit_share',
    'ring_plane_crossing',
    'ring_sun',
    'sliver_candidates',
    'sliver_half_width',
    'sliver_pixels',
    'spheroid_sky_points',
    'sun_direction',
    'sun_for_ring_elevation',
    'sun_transmission',
]

#: A unit vector or a point, as its three components.
Vec3 = tuple[float, float, float]

# The shaded pixels whose footprints are split at the ring boundaries at a time.  Each
# batch holds one radius per boundary per pixel, so a batch of this size keeps the
# temporaries near 30 MB for a ring system of 500 boundaries.
_FOOTPRINT_BATCH = 8192
# The sub-pixel samples along each side of a pixel over which the shadow and the ring emission
# are integrated together, and the pixels integrated at a time.
_SHARE_SAMPLES = 8
_SHARE_BATCH = 2048
# The relative spread of the samples' weights below which they emit alike.  The pixel then
# keeps the shadow's own lit fraction.
_SHARE_VARIATION_MIN = 1.0e-3
# A ring system whose projected minor axis is narrower than this many render pixels is a sliver:
# every pixel that holds its light spans thousands of ring-plane pixels across the ring.
_SLIVER_PX = 4.0
# The points of the outermost ring from which a perspective view finds the ring's minor axis.
_SLIVER_RING_POINTS = 720
# The samples across the band that a sliver fills in a pixel, and along the line of nodes.
_SLIVER_ACROSS = 96
_SLIVER_ALONG = 8
# A feature that the lattice's cells across the band cannot resolve gets more cells, so that
# each such feature holds at least this many of them across its radial width, up to a limit.
_SLIVER_CELLS_PER_FEATURE = 2.0
_SLIVER_ACROSS_MAX = 4096
# A sliver pixel's depth is that of the nearest point at which the opacity summed from the
# front reaches this share of the pixel's total.
_SLIVER_DEPTH_SHARE = 1.0e-3
# The band that holds a sliver's light is its minor axis times this, so that the samples
# across it keep their share of a ring however thin the ring is.
_SLIVER_BAND_SCALE = 1.5
# The pixels that may hold a sliver lie within this multiple of the system's outer radius,
# plus this many pixels, along the line of nodes.
_SLIVER_EXTENT_SCALE = 1.5
_SLIVER_EXTENT_MARGIN_PX = 2.0
# Of a pixel's points that carry optical depth, one in this many is evaluated for the planet's
# light.
_SHINE_STRIDE = 8
# The rows of the grid whose candidates are found at a time.
_SLIVER_STRIP_ROWS = 256
# A line direction component this small is zero.
_SLIVER_PARALLEL_EPS = 1.0e-12
# The samples that a batch of sliver pixels holds.
_SLIVER_BATCH_SAMPLES = 1 << 18


def _dot(a: Vec3, b: Vec3) -> float:
    """Return the dot product of two three-component vectors."""
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@dataclass(frozen=True)
class RingFrame:
    """The ring frame's axes, as unit vectors in the camera frame ``(p, q, w)``.

    Parameters:
        node_axis: The direction of the ascending node, longitude 0.
        plane_axis: The in-plane direction at longitude 90 degrees.
        pole: The ring pole, the north side of the ring plane.
    """

    node_axis: Vec3
    plane_axis: Vec3
    pole: Vec3

    def to_ring(self, vector: Vec3) -> Vec3:
        """Return a camera-frame vector's components in the ring frame.

        Parameters:
            vector: The vector's ``(p, q, w)`` components.

        Returns:
            Its components along the node axis, the plane axis, and the pole.
        """
        return (
            _dot(vector, self.node_axis),
            _dot(vector, self.plane_axis),
            _dot(vector, self.pole),
        )


def ring_frame(projection: RingProjection) -> RingFrame:
    """Return the ring frame of a ring plane seen through a view.

    A ring-plane point at ``(x, y)`` along the node axis and the plane axis appears on
    the sky where :func:`~spindoctor.sim.shared.ring_projection.ring_sky_from_plane`
    draws it, at the depth
    :func:`~spindoctor.sim.shared.ring_projection.ring_los_depth` gives it.  The frame is
    the one seen along the line of sight to the ring center, in perspective as in the
    orthographic view, so the scene's Sun makes its stated phase angle with the observer
    at the ring center.

    Parameters:
        projection: The view, its node angle including the camera roll.

    Returns:
        The ring frame.
    """
    node_axis, plane_axis, pole = ring_view_axes(projection)
    return RingFrame(node_axis=node_axis, plane_axis=plane_axis, pole=pole)


def sun_direction(*, illumination_angle_deg: float, phase_angle_deg: float) -> Vec3:
    """Return the unit direction toward the Sun in the camera frame ``(p, q, w)``.

    The direction is the one every body's shading uses
    (:func:`~spindoctor.sim.shared.lighting.illumination_vector`): the light comes from
    ``illumination_angle_deg`` in the image plane, 0 from the top of the frame and 90
    from ``+u``, and the angle between it and the direction to the observer is the phase
    angle.

    Parameters:
        illumination_angle_deg: The image-plane direction of the light, in degrees.
        phase_angle_deg: The phase angle, in degrees.

    Returns:
        The ``(p, q, w)`` components.
    """
    v, u, z = illumination_vector(
        illumination_angle=math.radians(illumination_angle_deg),
        phase_angle=math.radians(phase_angle_deg),
    )
    return (u, -v, z)


@dataclass(frozen=True)
class RingSun:
    """The direction toward the Sun in the ring frame.

    Parameters:
        x: The component along the node axis.
        y: The component along the plane axis.
        z: The component along the ring pole: the sine of the Sun's elevation.
    """

    x: float
    y: float
    z: float

    @property
    def elevation_deg(self) -> float:
        """The Sun's elevation above the ring plane, in degrees; negative south of it."""
        return math.degrees(math.asin(max(-1.0, min(1.0, self.z))))

    @property
    def longitude(self) -> float:
        """The Sun's ring longitude from the ascending node, in radians."""
        return math.atan2(self.y, self.x)

    @property
    def mu0(self) -> float:
        """The sine of the Sun's elevation, unsigned: the rings' slant factor for sunlight."""
        return abs(self.z)


_COPLANAR_TOLERANCE = 4e-16


def ring_sun(sun: Vec3, frame: RingFrame) -> RingSun:
    """Return the Sun's direction in a ring frame.

    Parameters:
        sun: The unit direction toward the Sun in the camera frame.
        frame: The ring frame.

    Returns:
        The direction in the ring frame.
    """
    x, y, z = frame.to_ring(sun)
    if abs(z) < _COPLANAR_TOLERANCE:
        # A Sun in the ring plane comes out of the trigonometry a few ulp off it.
        z = 0.0
    return RingSun(x=x, y=y, z=z)


def sun_for_ring_elevation(
    *,
    opening_deg_obs: float,
    opening_deg_sun: float,
    node_deg: float = 0.0,
    phase_angle_deg: float = 0.0,
) -> tuple[float, float]:
    """Return a scene Sun that stands at a given elevation above a ring plane.

    The Sun's angle from the observer's direction is at least the gap between the two
    opening angles and at most 180 degrees less their sum: the angles at which the Sun
    stands in the plane through the line of sight and the ring pole, on the observer's
    side of the pole and on the far side.  A phase angle outside that range is moved to
    its nearer end, so the Sun always stands at the wanted elevation.  Of the two
    directions that give the elevation at the phase angle, the one at the larger
    illumination angle, counted from the direction of the pole's image, is returned.

    Parameters:
        opening_deg_obs: The ring plane's opening angle toward the observer, in degrees.
        opening_deg_sun: The wanted elevation of the Sun above the ring plane, in degrees.
        node_deg: The sky position angle of the ascending node, in degrees.
        phase_angle_deg: The wanted phase angle, in degrees.

    Returns:
        ``(illumination_angle, phase_angle)`` in degrees: the illumination angle in
        [0, 360), and the phase angle used.
    """
    smallest = abs(opening_deg_obs - opening_deg_sun)
    largest = 180.0 - abs(opening_deg_obs + opening_deg_sun)
    phase = min(max(phase_angle_deg, smallest), largest)
    if phase == 0.0:
        return 0.0, 0.0
    sin_phase = math.sin(math.radians(phase))
    reach = sin_phase * math.cos(math.radians(opening_deg_obs))
    need = math.sin(math.radians(opening_deg_sun)) - math.cos(math.radians(phase)) * math.sin(
        math.radians(opening_deg_obs)
    )
    ratio = 1.0 if reach == 0.0 else max(-1.0, min(1.0, need / reach))
    return (math.degrees(math.acos(ratio)) - node_deg) % 360.0, phase


@dataclass(frozen=True)
class Spheroid:
    """An oblate planet whose pole is the ring pole.

    Parameters:
        equatorial_radius: The radius in the ring plane.
        polar_radius: The radius along the pole.
    """

    equatorial_radius: float
    polar_radius: float


@dataclass(frozen=True)
class RingPlanet:
    """The planet a ring system circles, as the ring renderer casts its shadow.

    Parameters:
        name: The planet's upper-cased body name.
        shape: The planet's radii, in render-grid units.
        surface: The planet's surface photometry, which gives the I/F of the light it
            reflects onto the rings (see :mod:`spindoctor.sim.render.rings.planetshine`).  A
            scene planet's is the law and coefficient with which its disc is drawn.
        view: The pinhole camera that sees the planet, in render-grid pixels, or None when
            the planet is drawn orthographically.
        rotation_z_deg: The in-plane rotation with which the planet is drawn, in degrees, roll
            included.  It is read only when ``view`` is given.
        sub_observer_lat_deg: The planet's sub-observer latitude, in degrees.  It is read
            only when ``view`` is given.
    """

    name: str
    shape: Spheroid
    surface: SurfaceReflectance
    view: BodyView | None = None
    rotation_z_deg: float = 0.0
    sub_observer_lat_deg: float = 0.0


def planet_view_projection(planet: RingPlanet, *, rings: RingProjection) -> RingProjection:
    """Return the view in which the body renderer draws the planet, as a ring view.

    The body renderer lifts the planet's pole direction in the image onto the plane
    perpendicular to the line of sight to the planet's center.  A ring view lifts the
    direction of the line of nodes instead.  The two agree on the optical axis and differ
    off it.  This view takes the opening angle from the planet's sub-observer latitude.
    Its node angle is the one whose lifted line of nodes is perpendicular to the lifted
    pole, so its pole is the pole the body renderer draws.

    Parameters:
        planet: The planet.
        rings: The view the rings are drawn in.  An orthographic planet has the view of
            the rings, since there the two lifts are the same.

    Returns:
        The view of the planet.
    """
    view = planet.view
    if view is None:
        return RingProjection(rings.opening_deg_obs, rings.node_deg)
    rotation = math.radians(planet.rotation_z_deg)
    pole, _, toward = view_axes(view, math.cos(rotation), math.sin(rotation))
    sight = (-toward[0], -toward[1], -toward[2])
    nodes = (
        sight[1] * pole[2] - sight[2] * pole[1],
        sight[2] * pole[0] - sight[0] * pole[2],
        sight[0] * pole[1] - sight[1] * pole[0],
    )
    # The image direction whose lift is the line of nodes lies in the (u, v) plane.
    along_u = nodes[0] - nodes[2] * sight[0] / sight[2]
    along_v = nodes[1] - nodes[2] * sight[1] / sight[2]
    return RingProjection(
        planet.sub_observer_lat_deg,
        math.degrees(math.atan2(-along_v, along_u)),
        distance=view.focal,
        axis_dv=view.axis_dv,
        axis_du=view.axis_du,
    )


def planet_shadow_function(
    r: NDArrayFloatType, lam: NDArrayFloatType, *, sun: RingSun, planet: Spheroid
) -> NDArrayFloatType:
    """Return a function of ring-plane position that is negative in the planet's shadow.

    The value is ``b**2 + (1 - k) * a**2 - Re**2`` on the side of the planet away from
    the Sun and ``r**2 - Re**2`` on the side facing it (see the module docstring), so it
    is zero on the shadow's boundary, continuous with a continuous gradient, and has
    units of length squared.

    Parameters:
        r: Ring-plane radii.
        lam: Ring-plane longitudes from the ascending node, in radians.
        sun: The Sun's direction in the ring frame.
        planet: The planet, in the unit of ``r``.

    Returns:
        The function's value at each point.
    """
    radius = planet.equatorial_radius
    ratio_sq = (planet.equatorial_radius / planet.polar_radius) ** 2
    sin_sq = sun.z * sun.z
    stretched = sin_sq * ratio_sq
    across_sun = stretched / ((1.0 - sin_sq) + stretched)
    turned = lam - sun.longitude
    along = r * np.cos(turned)
    across = r * np.sin(turned)
    # A perspective view's pixels above the plane's horizon have an infinite radius.  With
    # the Sun in the ring plane ``across_sun`` is zero, and zero times infinity is not a
    # number; the caller reads either as a point beyond the plane and leaves it lit.
    with np.errstate(invalid='ignore'):
        behind = across * across + across_sun * along * along - radius * radius
        facing = r * r - radius * radius
        result: NDArrayFloatType = np.where(along < 0.0, behind, facing)
    return result


def planet_shadow_lit_fraction(
    r: NDArrayFloatType, lam: NDArrayFloatType, *, sun: RingSun, planet: Spheroid
) -> NDArrayFloatType:
    """Return the fraction of each pixel outside the planet's shadow on the ring plane.

    ``r`` and ``lam`` are the ring-plane coordinates of a grid of pixel centers.  Each
    pixel's signed distance to the shadow's boundary, in pixels, is
    ``sqrt(F + Re**2) - Re``, with ``F`` from :func:`planet_shadow_function`, over the
    length of its gradient across the grid, and
    the lit fraction ramps from 0 to 1 over the one pixel centered on the boundary.  The
    gradient comes from the grid's own neighbors, so the distance holds in whatever
    projection placed the pixels.

    Parameters:
        r: Ring-plane radii of a two-dimensional grid of pixel centers, infinite where a
            line of sight never meets the plane.
        lam: Ring-plane longitudes of the same pixels, in radians.
        sun: The Sun's direction in the ring frame.
        planet: The planet, in the unit of ``r``.

    Returns:
        The lit fraction of each pixel, in [0, 1].
    """
    # The square root of the quadratic form, less the radius, is zero on the boundary
    # like the form itself and grows almost linearly across it, so its value over its
    # gradient is the distance to the boundary.
    radius = planet.equatorial_radius
    value = planet_shadow_function(r, lam, sun=sun, planet=planet)
    value += radius * radius
    np.maximum(value, 0.0, out=value)
    np.sqrt(value, out=value)
    value -= radius
    # A perspective view maps the pixels above the plane's horizon to an infinite radius,
    # where no shadow falls.  They take the largest finite value so that the gradient of
    # their neighbors stays finite, and are lit.
    beyond = ~np.isfinite(value)
    if bool(np.any(beyond)):
        finite = value[~beyond]
        value[beyond] = float(finite.max()) if finite.size else 0.0
    gradient_sq = np.zeros_like(value)
    for axis in range(value.ndim):
        if value.shape[axis] < 2:
            continue
        step = np.gradient(value, axis=axis)
        gradient_sq += step * step
    gradient = np.sqrt(gradient_sq)
    distance = np.divide(
        value, gradient, out=np.where(value < 0.0, -np.inf, np.inf), where=gradient > 0.0
    )
    lit: NDArrayFloatType = np.clip(0.5 + distance, 0.0, 1.0)
    lit[beyond] = 1.0
    return lit


def ring_plane_crossing(
    x: NDArrayFloatType, y: NDArrayFloatType, z: NDArrayFloatType, *, sun: RingSun
) -> tuple[NDArrayFloatType, NDArrayFloatType, NDArrayBoolType]:
    """Return where the ray from each point toward the Sun crosses the ring plane.

    Parameters:
        x: The points' components along the node axis.
        y: The points' components along the plane axis.
        z: The points' components along the ring pole.
        sun: The Sun's direction in the ring frame.

    Returns:
        ``(r, lam, crosses)``: the crossing's ring-plane radius and longitude in
        radians, and whether the ray crosses the plane on its way to the Sun, which it
        does from a point on the side of the plane away from the Sun.  Where it does not,
        ``r`` and ``lam`` are 0.
    """
    crosses: NDArrayBoolType = (z * sun.z) < 0.0
    distance = np.divide(-z, sun.z, out=np.zeros_like(z), where=crosses)
    cross_x = np.where(crosses, x + distance * sun.x, 0.0)
    cross_y = np.where(crosses, y + distance * sun.y, 0.0)
    r = stable_hypot(cross_x, cross_y)
    lam = np.mod(np.arctan2(cross_y, cross_x), 2.0 * math.pi)
    return r, lam, crosses


def spheroid_sky_points(
    dv: NDArrayFloatType,
    du: NDArrayFloatType,
    *,
    projection: RingProjection,
    planet: Spheroid,
) -> tuple[NDArrayFloatType, NDArrayFloatType, NDArrayFloatType, NDArrayBoolType]:
    """Return the planet's surface point under each pixel, as the body renderer draws it.

    The body renderer draws the planet in its own view.  That view can differ from the view
    the rings are drawn in.  Each pixel's line of sight follows that view: parallel to the
    viewing axis of the ring frame at the planet's center for an orthographic view, or
    from the camera for a perspective one.  The point is the line's nearer meeting with
    the spheroid.

    Parameters:
        dv: Pixel offsets from the planet's center along ``v``.
        du: The same pixels' offsets along ``u``.
        projection: The view in which the planet is drawn, with the planet's center at
            the ring center.
        planet: The planet, in the unit of the offsets.

    Returns:
        ``(x, y, z, hit)``: the point's components in the ring frame, and whether the
        line meets the planet.  Where it does not, the components are those of the
        line's closest approach to the planet's surface.
    """
    scale = (planet.equatorial_radius, planet.equatorial_radius, planet.polar_radius)
    origin, direction = ring_sight_rays(dv, du, projection=projection)
    start = [origin[i] / scale[i] for i in range(3)]
    along = [direction[i] / scale[i] for i in range(3)]
    leading = sum(component * component for component in along)
    half_middle = sum(s * a for s, a in zip(start, along, strict=True))
    constant = sum(s * s for s in start) - 1.0
    discriminant = half_middle * half_middle - leading * constant
    hit: NDArrayBoolType = np.greater_equal(discriminant, 0.0)
    depth = (-half_middle - np.sqrt(np.maximum(discriminant, 0.0))) / leading
    x, y, z = ((start[i] + depth * along[i]) * scale[i] for i in range(3))
    return x, y, z, hit


def sun_transmission(tau: NDArrayFloatType, *, mu0: float) -> NDArrayFloatType:
    """Return the fraction of sunlight that crosses a ring of optical depth ``tau``.

    Parameters:
        tau: The normal optical depth.
        mu0: The sine of the Sun's elevation above the ring plane, positive.

    Returns:
        ``exp(-tau / mu0)``.
    """
    result: NDArrayFloatType = np.exp(-tau / mu0)
    return result


@dataclass(frozen=True)
class RingTauField:
    """A ring system's optical depth at any ring-plane point.

    Parameters:
        placed: The placed features, in render-grid units, in the ring plane.
        moonlets: The ring system's moonlets, whose propellers disturb the optical depth.
        grid: The render grid, which converts the moonlets' pixel lengths.
        epoch: The ring epoch in TDB seconds.
        time: The scene time in TDB seconds.
    """

    placed: tuple[PlacedFeature, ...]
    moonlets: tuple[RingMoonlet, ...]
    grid: RenderGrid
    epoch: float
    time: float

    def tau(self, r: NDArrayFloatType, lam: NDArrayFloatType) -> NDArrayFloatType:
        """Return the composed optical depth at ring-plane points.

        The features compose as they do in the rendered rings: each adds its optical
        depth, a gap takes its own away, the sum is clipped at zero, and each propeller
        then scales it by its lobes' factor.

        Parameters:
            r: One-dimensional ring-plane radii, in render-grid units.
            lam: The points' longitudes from the ascending node, in radians.

        Returns:
            The optical depth at each point.
        """
        total = np.zeros_like(r)
        for item, sel, contribution in self._contributions(r, lam):
            if item.layout.subtracts:
                if item.depth_share is not None:
                    contribution = contribution * item.depth_share(r=r[sel], lam=lam[sel])
                total[sel] -= contribution
            else:
                share = (
                    None if item.depth_share is None else item.depth_share(r=r[sel], lam=lam[sel])
                )
                total[sel] += wave_with_shared_troughs(item, contribution, share)
        clipped: NDArrayFloatType = np.clip(total, 0.0, None)
        for moonlet in self.moonlets:
            propeller = moonlet.propeller
            if propeller is not None:
                clipped *= propeller_tau_factor(moonlet, propeller, r=r, lam=lam, grid=self.grid)
        return clipped

    def _contributions(
        self, r: NDArrayFloatType, lam: NDArrayFloatType
    ) -> Iterator[tuple[PlacedFeature, NDArrayBoolType, NDArrayFloatType]]:
        """Yield each placed feature's optical depth at the points that its radial range holds.

        Parameters:
            r: One-dimensional ring-plane radii, in render-grid units.
            lam: The points' longitudes from the ascending node, in radians.

        Returns:
            For each feature that holds a point, the feature, the mask of the points that it holds,
            and its optical depth at them.
        """
        for item in self.placed:
            sel = (r >= item.lo) & (r <= item.hi)
            if not bool(np.any(sel)):
                continue
            bounds = feature_boundaries(
                item.orbit,
                item.outer_orbit,
                lam[sel],
                epoch=self.epoch,
                time=self.time,
                structure=item.structure,
            )
            yield item, sel, feature_tau(item.layout, r[sel], bounds)

    def mean_photometry(
        self, r: NDArrayFloatType, lam: NDArrayFloatType, *, phase_angle: float
    ) -> tuple[NDArrayFloatType, NDArrayFloatType, NDArrayFloatType]:
        """Return the means of ``A/4 * P``, the albedo, and the brightness at points.

        Each is a mean over the optical depth.

        The means are the ones that the rendered rings take: each feature's albedo and phase
        factor, scaled by its brightness, weighted by its positive optical depth.

        Parameters:
            r: One-dimensional ring-plane radii, in render-grid units.
            lam: The points' longitudes from the ascending node, in radians.
            phase_angle: The phase angle in radians.

        Returns:
            The mean ``A/4 * P``, the mean albedo, and the mean brightness factor at each
            point, 0 where no feature has optical depth.  The brightness scales the multiple
            scattering.
        """
        tau = np.zeros_like(r)
        ap_weighted = np.zeros_like(r)
        ap_weight = np.zeros_like(r)
        albedo_weighted = np.zeros_like(r)
        gain_weighted = np.zeros_like(r)
        for item, sel, contribution in self._contributions(r, lam):
            accumulate_feature(
                item,
                contribution,
                tau=tau,
                ap_weighted=ap_weighted,
                ap_weight=ap_weight,
                sel=sel,
                phase_angle=phase_angle,
                brightness=None
                if item.brightness is None
                else item.brightness(r=r[sel], lam=lam[sel]),
                albedo_weighted=albedo_weighted,
                gain_weighted=gain_weighted,
                depth_share=None
                if item.depth_share is None
                else item.depth_share(r=r[sel], lam=lam[sel]),
            )
        mean_ap: NDArrayFloatType = np.divide(
            ap_weighted, ap_weight, out=np.zeros_like(r), where=ap_weight > 0.0
        )
        mean_albedo: NDArrayFloatType = np.divide(
            albedo_weighted, ap_weight, out=np.zeros_like(r), where=ap_weight > 0.0
        )
        mean_gain: NDArrayFloatType = np.divide(
            gain_weighted, ap_weight, out=np.zeros_like(r), where=ap_weight > 0.0
        )
        return mean_ap, mean_albedo, mean_gain

    def mean_ap(
        self, r: NDArrayFloatType, lam: NDArrayFloatType, *, phase_angle: float
    ) -> NDArrayFloatType:
        """Return the mean of ``A/4 * P`` over the optical depth at ring-plane points.

        Parameters:
            r: One-dimensional ring-plane radii, in render-grid units.
            lam: The points' longitudes from the ascending node, in radians.
            phase_angle: The phase angle in radians.

        Returns:
            The mean at each point, 0 where no feature has optical depth.
        """
        return self.mean_photometry(r, lam, phase_angle=phase_angle)[0]

    def breakpoints(self, lam: NDArrayFloatType) -> list[NDArrayFloatType]:
        """Return the radii where the optical depth steps or bends, at longitudes ``lam``.

        Parameters:
            lam: One-dimensional ring-plane longitudes, in radians.

        Returns:
            One array of radii per boundary of every feature, each one entry per
            longitude.
        """
        radii: list[NDArrayFloatType] = []
        for item in self.placed:
            bounds = feature_boundaries(
                item.orbit,
                item.outer_orbit,
                lam,
                epoch=self.epoch,
                time=self.time,
                structure=item.structure,
            )
            radii.extend(feature_breakpoint_radii(item.layout, bounds))
        return radii


def footprint_sun_transmission(
    field: RingTauField,
    r: NDArrayFloatType,
    lam: NDArrayFloatType,
    *,
    length: NDArrayFloatType,
    mu0: float,
) -> NDArrayFloatType:
    """Return the sunlight crossing the rings, averaged over each pixel's radial footprint.

    Each footprint is ``length`` long in radius and centered on ``r``.  A footprint that
    no ring boundary crosses takes the transmission at its center.  One that boundaries
    cross is split at each of them, and its transmission is the length-weighted mean of
    the pieces' transmissions, each taken at the piece's midpoint.  The footprints are
    split a batch at a time, which bounds the temporaries and leaves each footprint's
    result as it is.

    Parameters:
        field: The ring system's optical depth.
        r: One-dimensional ring-plane radii of the footprints' centers.
        lam: The footprints' longitudes, in radians.
        length: Each footprint's radial length, in the unit of ``r``.
        mu0: The sine of the Sun's elevation above the ring plane, positive.

    Returns:
        The transmitted fraction of sunlight for each footprint.
    """
    transmission = np.empty_like(r)
    for start in range(0, r.size, _FOOTPRINT_BATCH):
        batch = slice(start, start + _FOOTPRINT_BATCH)
        transmission[batch] = _footprint_batch(
            field, r[batch], lam[batch], length=length[batch], mu0=mu0
        )
    return transmission


def _footprint_batch(
    field: RingTauField,
    r: NDArrayFloatType,
    lam: NDArrayFloatType,
    *,
    length: NDArrayFloatType,
    mu0: float,
) -> NDArrayFloatType:
    """Return :func:`footprint_sun_transmission` for one batch of footprints."""
    transmission = sun_transmission(field.tau(r, lam), mu0=mu0)
    radii = field.breakpoints(lam)
    if not radii:
        return transmission
    low = r - 0.5 * length
    high = r + 0.5 * length
    stacked = np.stack(radii)
    inside = (stacked > low) & (stacked < high)
    cut = np.flatnonzero(inside.any(axis=0))
    if cut.size == 0:
        return transmission
    rows = inside[:, cut].any(axis=1)
    cut_inside = inside[rows][:, cut]
    cut_low = low[cut]
    cut_high = high[cut]
    edges = np.where(cut_inside, stacked[rows][:, cut], cut_high)
    edges = np.sort(np.vstack([cut_low[np.newaxis], edges, cut_high[np.newaxis]]), axis=0)
    middles = 0.5 * (edges[1:] + edges[:-1])
    widths = np.diff(edges, axis=0)
    piece_lam = np.broadcast_to(lam[cut], middles.shape)
    piece_tau = field.tau(middles.ravel(), piece_lam.ravel()).reshape(middles.shape)
    pieces = sun_transmission(piece_tau, mu0=mu0) * widths
    transmission[cut] = pieces.sum(axis=0) / (cut_high - cut_low)
    return transmission


@dataclass(frozen=True)
class RingShadowCaster:
    """What the planet's renderer needs to cast the rings' shadow on it.

    Parameters:
        planet_name: The upper-cased name of the planet the rings circle.
        frame: The ring frame, as the rings are drawn (with any camera roll).
        projection: The view the rings are drawn in.
        planet_projection: The view in which the planet is drawn: the camera that sees the
            planet in perspective, or the orthographic view.
        sun: The Sun's direction in the ring frame.
        planet: The planet, in render-grid units.
        field: The ring system's optical depth.
    """

    planet_name: str
    frame: RingFrame
    projection: RingProjection
    planet_projection: RingProjection
    sun: RingSun
    planet: Spheroid
    field: RingTauField

    def to_ring_frame(
        self, x: NDArrayFloatType, y: NDArrayFloatType, z: NDArrayFloatType
    ) -> tuple[NDArrayFloatType, NDArrayFloatType, NDArrayFloatType]:
        """Turn points from the planet's frame into the frame the rings and the Sun are in.

        The planet is drawn in its own view, whose node angle can differ from the rings'
        off the optical axis (see :func:`planet_view_projection`).  Both frames lie in the
        same camera space at the planet's center, so a point keeps its camera-space position
        and takes the coordinates along the rings' axes.  The axes are those the two views'
        sight rays use.  They depend on the planet's offset from the optical axis.  The two
        frames are the same when the planet is drawn in the rings' view.

        Parameters:
            x: The points' components along the planet frame's node axis.
            y: The components along its plane axis.
            z: The components along its pole.

        Returns:
            The components along the rings' node axis, plane axis, and pole.
        """
        planet_axes = ring_camera_axes(self.planet_projection)
        ring_axes = ring_camera_axes(self.projection)
        if planet_axes == ring_axes:
            return x, y, z
        along = [
            sum(a * b for a, b in zip(ring, planet, strict=True))
            for ring in ring_axes
            for planet in planet_axes
        ]
        return (
            along[0] * x + along[1] * y + along[2] * z,
            along[3] * x + along[4] * y + along[5] * z,
            along[6] * x + along[7] * y + along[8] * z,
        )

    def transmission(
        self, dv: NDArrayFloatType, du: NDArrayFloatType, *, width: float = 1.0
    ) -> NDArrayFloatType:
        """Return the sunlight that reaches the planet under each pixel of a grid.

        Parameters:
            dv: A two-dimensional grid of pixel-center offsets from the planet's center
                along ``v``, in render-grid pixels.
            du: The same pixels' offsets along ``u``.
            width: The width of one grid pixel, in render-grid pixels: 1 for pixels of the
                render grid, and less for the pixels of a body drawn on a finer grid.

        Returns:
            The fraction of sunlight that crosses the rings to the planet's visible
            surface under each pixel: 1 off the planet, on its side of the ring plane
            facing the Sun, and wherever the Sun stands in the ring plane.
        """
        dv, du = np.broadcast_arrays(dv, du)
        result = np.ones(dv.shape, dtype=np.float64)
        if self.sun.mu0 == 0.0 or not self.field.placed:
            return result
        x, y, z, hit = spheroid_sky_points(
            dv, du, projection=self.planet_projection, planet=self.planet
        )
        r, lam, crosses = ring_plane_crossing(*self.to_ring_frame(x, y, z), sun=self.sun)
        shaded = hit & crosses
        if not bool(np.any(shaded)):
            return result
        r_center = r[shaded]
        result[shaded] = footprint_sun_transmission(
            self.field,
            r_center,
            lam[shaded],
            length=self._footprint_length(dv[shaded], du[shaded], r_center, width=width),
            mu0=self.sun.mu0,
        )
        return result

    def _footprint_length(
        self,
        dv: NDArrayFloatType,
        du: NDArrayFloatType,
        r_center: NDArrayFloatType,
        *,
        width: float,
    ) -> NDArrayFloatType:
        """Return each pixel's radial footprint where its ray crosses the ring plane.

        The length is how much the crossing radius changes across the pixel, from the
        crossings of the rays through the midpoints of its four sides: the same
        footprint the rings are drawn with, of the pixel's own width.  A side whose ray does
        not cross the plane takes the pixel center's crossing.

        Parameters:
            dv: Pixel-center offsets from the planet's center along ``v``.
            du: The same pixels' offsets along ``u``.
            r_center: The crossing radius of each pixel center's ray.
            width: The width of one pixel, in render-grid pixels.

        Returns:
            The radial length of each pixel's footprint.
        """

        def side_radius(side_dv: NDArrayFloatType, side_du: NDArrayFloatType) -> NDArrayFloatType:
            x, y, z, _ = spheroid_sky_points(
                side_dv, side_du, projection=self.planet_projection, planet=self.planet
            )
            r, _, crosses = ring_plane_crossing(*self.to_ring_frame(x, y, z), sun=self.sun)
            side: NDArrayFloatType = np.where(crosses, r, r_center)
            return side

        half = 0.5 * width
        across_v = side_radius(dv + half, du) - side_radius(dv - half, du)
        across_u = side_radius(dv, du + half) - side_radius(dv, du - half)
        length: NDArrayFloatType = stable_hypot(across_v, across_u)
        return length


def ring_lit_share(
    lit_fraction: NDArrayFloatType,
    emitting: NDArrayBoolType,
    *,
    field: RingTauField,
    center_v: float,
    center_u: float,
    projection: RingProjection,
    sun: RingSun,
    planet: Spheroid,
    mu: float | NDArrayFloatType,
    mu0: float,
    face_lit: bool,
    phase_angle: float,
) -> NDArrayFloatType:
    """Return the share of each pixel's ring light that the planet's shadow leaves.

    The pixel's shadow coverage and its ring coverage are not independent where the
    shadow's edge and a ring edge cross the same pixel.  The product of the two shares
    therefore dims a pixel whose ring material all lies in the lit part.  A pixel that
    the shadow's edge cuts is sampled on a grid of :data:`_SHARE_SAMPLES` points on a side.
    Each sample weighs by the light that the ring there emits, the single-scattering factor
    of its optical depth times the albedo and phase factor of the features that supply it,
    and counts as lit outside the shadow.  The share is the
    weighted lit sum over the weight.  A pixel whose samples all emit alike, or none of
    which emits, keeps the shadow's own lit fraction.  Samples emit alike when their
    weights differ by less than :data:`_SHARE_VARIATION_MIN` of the largest.

    Parameters:
        lit_fraction: The fraction of each pixel outside the planet's shadow, from
            :func:`planet_shadow_lit_fraction`.
        emitting: Which pixels carry ring light.
        field: The ring system's optical depth.
        center_v: The ring center's v on the render grid.
        center_u: The ring center's u on the render grid.
        projection: The view on the render grid.
        sun: The Sun's direction in the ring frame.
        planet: The planet, in render-grid units.
        mu: The viewing cosine, one value or one per pixel.
        mu0: The sine of the Sun's elevation, the cosine that the light takes.
        face_lit: Whether the observer sees the face that the Sun lights.
        phase_angle: The phase angle in radians.

    Returns:
        The multiplier of each pixel's ring light.
    """
    share = lit_fraction.copy()
    cut = np.argwhere(emitting & (lit_fraction > 0.0) & (lit_fraction < 1.0))
    if cut.size == 0:
        return share
    side = (np.arange(_SHARE_SAMPLES) + 0.5) / _SHARE_SAMPLES - 0.5
    offset_v, offset_u = (a.ravel() for a in np.meshgrid(side, side, indexing='ij'))
    for start in range(0, cut.shape[0], _SHARE_BATCH):
        rows = cut[start : start + _SHARE_BATCH]
        dv = rows[:, :1] + PIXEL_CENTER_TO_CORNER_PX - center_v + offset_v
        du = rows[:, 1:] + PIXEL_CENTER_TO_CORNER_PX - center_u + offset_u
        r, lam, _x, _y = ring_plane_from_sky(dv, du, projection=projection)
        tau = field.tau(r.ravel(), lam.ravel()).reshape(r.shape)
        view = mu[rows[:, 0], rows[:, 1]][:, np.newaxis] if isinstance(mu, np.ndarray) else mu
        ap = field.mean_ap(r.ravel(), lam.ravel(), phase_angle=phase_angle).reshape(r.shape)
        weight = (
            ring_reflection_factor(tau, np.broadcast_to(view, tau.shape), mu0, lit=face_lit) * ap
        )
        with np.errstate(invalid='ignore'):
            outside = planet_shadow_function(r, lam, sun=sun, planet=planet) >= 0.0
        total = weight.sum(axis=1)
        spread = weight.max(axis=1) - weight.min(axis=1)
        varies = (total > 0.0) & (spread > _SHARE_VARIATION_MIN * weight.max(axis=1))
        weighted = np.divide(
            (weight * outside).sum(axis=1), total, out=np.zeros_like(total), where=total > 0.0
        )
        keep = rows[varies]
        share[keep[:, 0], keep[:, 1]] = weighted[varies]
    return share


def _square_chord(
    offset_across: NDArrayFloatType, cos: float, sin: float
) -> tuple[NDArrayFloatType, NDArrayFloatType]:
    """Return where a pixel's square lies along a line at each offset across the line.

    A point at ``a`` along the line of nodes and ``b`` across it is at ``(-a * sin + b * cos,
    a * cos + b * sin)`` from the pixel's center in (v, u).  The square is the points where
    both are within half a pixel.

    Parameters:
        offset_across: The offset ``b`` of each line across the line of nodes.
        cos: The cosine of the line's position angle.
        sin: The sine of the line's position angle.

    Returns:
        The smallest and largest ``a`` inside the square at each ``b``, equal or reversed
        where the line misses the square.
    """
    low = np.full(offset_across.shape, -np.inf)
    high = np.full(offset_across.shape, np.inf)
    # v = -a * sin + b * cos and u = a * cos + b * sin, each within half a pixel.
    for slope, intercept in ((-sin, offset_across * cos), (cos, offset_across * sin)):
        if abs(slope) < _SLIVER_PARALLEL_EPS:
            outside = np.abs(intercept) > 0.5
            low = np.where(outside, np.inf, low)
            high = np.where(outside, -np.inf, high)
            continue
        ends = ((-0.5 - intercept) / slope, (0.5 - intercept) / slope)
        low = np.maximum(low, np.minimum(*ends))
        high = np.minimum(high, np.maximum(*ends))
    return low, high


@dataclass(frozen=True)
class SliverPixels:
    """The pixels of a ring system seen edge-on, integrated over their samples.

    Parameters:
        pixels: The flat indices of the integrated pixels.
        intensity: Each pixel's ring light, with the planet's shadow in it.
        transmission: Each pixel's transmission, within 0 and 1.
        covered: Whether any of the pixel's points carries optical depth.
        planetshine: Each pixel's planetshine, or None where it was not asked for.
        los_depth: Each pixel's line-of-sight depth in the ring plane, taken at its nearest
            point that holds a share of its opacity, or NaN where no point carries opacity.
    """

    pixels: NDArrayIntType
    intensity: NDArrayFloatType
    transmission: NDArrayFloatType
    covered: NDArrayBoolType
    planetshine: NDArrayFloatType | None
    los_depth: NDArrayFloatType


def sliver_candidates(
    shape: tuple[int, int],
    *,
    half_width: float,
    outer_radius: float,
    center_v: float,
    center_u: float,
    node_deg: float,
) -> NDArrayBoolType:
    """Return the pixels whose squares can hold a sliver, from the ring geometry alone.

    Parameters:
        shape: The render grid's rows and columns.
        half_width: The half width of the band about the line of nodes.
        outer_radius: The outermost ring's radius, in render pixels.
        center_v: The ring center's v on the render grid.
        center_u: The ring center's u on the render grid.
        node_deg: The sky position angle of the line of nodes.

    Returns:
        A mask of the pixels within the band's width of the line of nodes and within the
        rings' reach along it, with a pixel's own reach added.
    """
    cos, sin = math.cos(math.radians(node_deg)), math.sin(math.radians(node_deg))
    reach = 0.5 * (abs(cos) + abs(sin))
    along_limit = _SLIVER_EXTENT_SCALE * outer_radius + _SLIVER_EXTENT_MARGIN_PX + reach
    mask = np.zeros(shape, dtype=np.bool_)
    pu = np.arange(shape[1]) + PIXEL_CENTER_TO_CORNER_PX - center_u
    for first in range(0, shape[0], _SLIVER_STRIP_ROWS):
        rows = np.arange(first, min(first + _SLIVER_STRIP_ROWS, shape[0]))
        pv = (rows + PIXEL_CENTER_TO_CORNER_PX - center_v)[:, np.newaxis]
        across = pv * cos + pu[np.newaxis, :] * sin
        along = -pv * sin + pu[np.newaxis, :] * cos
        mask[rows] = (np.abs(across) <= half_width + reach) & (np.abs(along) <= along_limit)
    return mask


def sliver_half_width(outer_radius: float, projection: RingProjection) -> float:
    """Return the half width of the band that holds a ring system seen edge-on, or 0.

    A ring system whose projected minor axis is a fraction of a pixel puts all of its light
    in a sliver of each pixel that holds it, while the pixel spans thousands of ring-plane
    pixels across the ring.  The radial footprint and a few samples of the pixel place such a
    sliver by the pixel grid as it moves across it.  The minor axis is the outermost ring's
    farthest distance from the line of nodes: ``outer_radius * sin(B)`` in the orthographic
    view, and in perspective the farthest of the ring's projected points, where the near arm
    lies farther out than the far arm.

    Parameters:
        outer_radius: The outermost ring's radius, in render pixels.
        projection: The view on the render grid.

    Returns:
        The half width, in render pixels, of the band about the line of nodes that holds the
        light, or 0 where the ring system is not a sliver, which includes rings without an
        outer edge.
    """
    if not math.isfinite(outer_radius):
        return 0.0
    if not projection.perspective:
        minor_axis_px = abs(math.sin(math.radians(projection.opening_deg_obs))) * outer_radius
    else:
        lam = np.linspace(0.0, 2.0 * math.pi, _SLIVER_RING_POINTS, endpoint=False)
        dv, du = ring_sky_from_plane(np.full(lam.shape, outer_radius), lam, projection=projection)
        node = math.radians(projection.node_deg)
        across = np.abs(dv * math.cos(node) + du * math.sin(node))
        minor_axis_px = float(np.max(across)) if np.isfinite(across).all() else math.inf
    if not minor_axis_px < _SLIVER_PX:
        return 0.0
    return _SLIVER_BAND_SCALE * max(minor_axis_px, 0.0)


AzimuthalFactor = Callable[[NDArrayFloatType, NDArrayFloatType], NDArrayFloatType]
"""Gives the system's azimuthal brightness factor at ring-plane points, from their radii and
longitudes."""

PlanetshineAt = Callable[
    [
        NDArrayFloatType,
        NDArrayFloatType,
        NDArrayFloatType,
        NDArrayFloatType,
        list[NDArrayFloatType],
    ],
    NDArrayFloatType,
]
"""Gives the planet's light at one-dimensional ring-plane points.

The arguments are the points' radii and longitudes, their optical depths and viewing cosines,
and, for each albedo and phase law, its share of the optical depth.
"""


def _sample_planetshine(
    field: RingTauField,
    r: NDArrayFloatType,
    lam: NDArrayFloatType,
    tau: NDArrayFloatType,
    mu: NDArrayFloatType,
    law_of_item: Sequence[int | None],
    planetshine_at: PlanetshineAt,
    *,
    phase_angle: float,
) -> NDArrayFloatType:
    """Return the planet's light at sample points, with the shares of their laws weighed."""
    flat_r, flat_lam = r.ravel(), lam.ravel()
    position = {id(item): index for index, item in enumerate(field.placed)}
    laws = max((law for law in law_of_item if law is not None), default=-1) + 1
    shares = [np.zeros(flat_r.shape) for _ in range(laws)]
    supplied = np.zeros(flat_r.shape)
    for item, sel, contribution in field._contributions(flat_r, flat_lam):
        law = law_of_item[position[id(item)]] if position[id(item)] < len(law_of_item) else None
        if item.layout.subtracts or item.troughs_only or law is None:
            continue
        positive = np.clip(contribution, 0.0, None)
        supplied[sel] += positive
        if item.brightness is not None:
            positive = positive * item.brightness(r=flat_r[sel], lam=flat_lam[sel])
        shares[law][sel] += positive
    # The sampled optical depth includes the gaps and propellers, so the shares of the laws
    # sum to one where any feature supplies light.
    scale = np.divide(1.0, supplied, out=np.zeros(flat_r.shape), where=supplied > 0.0)
    light = planetshine_at(
        flat_r, flat_lam, tau.ravel(), mu.ravel(), [share * scale for share in shares]
    )
    return light.reshape(r.shape)


def _sliver_across(field: RingTauField, half_width: float, projection: RingProjection) -> int:
    """Return the lattice's cells across the band, enough to resolve the narrowest feature.

    A cell across the band spans its share of the band's width divided by the sine of the
    opening angle in ring-plane radius.  A feature narrower than a few of those cells can
    fall between the lattice's rows, so the cells grow until the narrowest feature holds
    :data:`_SLIVER_CELLS_PER_FEATURE` of them, up to a limit.  A feature's radial width is the
    separation of its drawn boundaries, without the margin that the placement adds.

    Parameters:
        field: The ring system's optical depth.
        half_width: The half width of the band about the line of nodes.
        projection: The view on the render grid.

    Returns:
        The number of cells across the band.
    """
    widths = [
        item.layout.width if item.outer_orbit is None else item.outer_orbit.a - item.orbit.a
        for item in field.placed
    ]
    positive = [float(width) for width in widths if width is not None and width > 0.0]
    mu = abs(math.sin(math.radians(projection.opening_deg_obs)))
    if not positive or mu <= 0.0:
        return _SLIVER_ACROSS
    needed = math.ceil(_SLIVER_CELLS_PER_FEATURE * 2.0 * half_width / (mu * min(positive)))
    return int(min(max(needed, _SLIVER_ACROSS), _SLIVER_ACROSS_MAX))


def sliver_pixels(
    candidates: NDArrayBoolType,
    *,
    half_width: float,
    field: RingTauField,
    center_v: float,
    center_u: float,
    projection: RingProjection,
    sun: RingSun,
    planet: Spheroid | None,
    multiple_mu: float,
    mu0: float,
    face_lit: bool,
    phase_angle: float,
    law_of_item: Sequence[int | None] = (),
    planetshine_at: PlanetshineAt | None = None,
    azimuthal_factor: AzimuthalFactor | None = None,
) -> SliverPixels:
    """Integrate the pixels of a ring system seen edge-on over samples of the pixel.

    Each pixel takes the mean over a lattice of points in the part of its square that lies
    within ``half_width`` of the line of nodes, which is where the rings are.  The lattice is
    aligned with the line.  A point has the ring light of its own optical depth and viewing
    cosine, darkened by the planet's shadow where the point lies in it, and the transmission
    of its own optical depth.  The mean is exact in the limit of many points whatever the
    pixel's footprint, so a sliver that crosses the pixel grid keeps its light.

    Parameters:
        candidates: The pixels that may hold ring light, as a mask of the render grid.
        half_width: The half width of the band about the line of nodes, from
            :func:`sliver_half_width`.
        field: The ring system's optical depth.
        center_v: The ring center's v on the render grid.
        center_u: The ring center's u on the render grid.
        projection: The view on the render grid.
        sun: The Sun's direction in the ring frame.
        planet: The planet, in render-grid units, or None for no shadow.
        multiple_mu: The viewing cosine at which the multiple-scattering table is read.
        mu0: The sine of the Sun's elevation, the cosine that the light takes.
        face_lit: Whether the observer sees the face that the Sun lights.
        phase_angle: The phase angle in radians.
        law_of_item: For each of the field's placed features, the position in the planet's
            light of the albedo and phase law that it has, or None for a gap.
        planetshine_at: Gives the planet's light at ring-plane points, from their radii,
            longitudes, optical depths, viewing cosines, and each law's share of the optical
            depth, or None for no planetshine.
        azimuthal_factor: Gives the system's azimuthal brightness factor at ring-plane points
            from their radii and longitudes, or None for a system without azimuthal
            structure.  It scales each point's light, and its planetshine, where the point
            lies.

    Returns:
        The integrated pixels, with the planet's light where ``planetshine_at`` is given.
    """
    pixels = np.flatnonzero(candidates)
    cos, sin = (
        math.cos(math.radians(projection.node_deg)),
        math.sin(math.radians(projection.node_deg)),
    )
    reach = 0.5 * (abs(cos) + abs(sin))
    # The lattice's rows across the band, and its points along the line of nodes.
    cells = _sliver_across(field, half_width, projection)
    along = (np.arange(_SLIVER_ALONG) + 0.5) / _SLIVER_ALONG
    batch = max(1, _SLIVER_BATCH_SAMPLES // (_SLIVER_ALONG * cells))
    intensity = np.zeros(pixels.size)
    transmission = np.ones(pixels.size)
    covered = np.zeros(pixels.size, dtype=np.bool_)
    shine = np.zeros(pixels.size)
    los_depth = np.full(pixels.size, np.nan)
    arms: dict[float, CircleArms] = {}
    for start in range(0, pixels.size, batch):
        flat = pixels[start : start + batch]
        rows, cols = np.divmod(flat, candidates.shape[1])
        pv = rows + PIXEL_CENTER_TO_CORNER_PX - center_v
        pu = cols + PIXEL_CENTER_TO_CORNER_PX - center_u
        # The pixel's center is this far from the line of nodes, across it.
        distance = pv * cos + pu * sin
        low = np.maximum(-reach, -half_width - distance)
        high = np.minimum(reach, half_width - distance)
        # Each lattice row lies across the line at ``offset_across``, within the part of the
        # band that the features' radial spans reach, and holds the chord of the pixel's square
        # along the line there.
        lattice = sliver_rows(
            field.placed,
            projection,
            along_center=-pv * sin + pu * cos,
            across_center=distance,
            reach=reach,
            low=low,
            high=high,
            cells=cells,
            arms=arms,
        )
        offset_across = lattice.offset
        chord_low, chord_high = _square_chord(offset_across, cos, sin)
        chord = np.maximum(chord_high - chord_low, 0.0)
        chord_low = np.where(chord > 0.0, chord_low, 0.0)
        offset_along = chord_low[:, :, np.newaxis] + along * chord[:, :, np.newaxis]
        offset_v = -offset_along * sin + offset_across[:, :, np.newaxis] * cos
        offset_u = offset_along * cos + offset_across[:, :, np.newaxis] * sin
        # Each point stands for the cell of its row's chord and the row's width.
        cell = chord * lattice.width / _SLIVER_ALONG
        weight = np.broadcast_to(cell[:, :, np.newaxis], offset_v.shape).reshape(flat.size, -1)
        # The chords' midpoint sum can pass the pixel's area by a little; no pixel holds more.
        weight = weight / np.maximum(weight.sum(axis=1, keepdims=True), 1.0)
        dv = (pv[:, np.newaxis, np.newaxis] + offset_v).reshape(flat.size, -1)
        du = (pu[:, np.newaxis, np.newaxis] + offset_u).reshape(flat.size, -1)
        r, lam, x, y = ring_plane_from_sky(dv, du, projection=projection)
        tau = field.tau(r.ravel(), lam.ravel()).reshape(r.shape)
        ap, albedo, gain = (
            part.reshape(r.shape)
            for part in field.mean_photometry(r.ravel(), lam.ravel(), phase_angle=phase_angle)
        )
        mu = ring_view_cosine(x, y, projection=projection)
        light = ring_reflection_factor(tau, mu, mu0, lit=face_lit) * ap
        light = light + gain * ring_multiple_scattering(tau, albedo, multiple_mu, mu0, lit=face_lit)
        if planet is not None:
            with np.errstate(invalid='ignore'):
                light = light * (planet_shadow_function(r, lam, sun=sun, planet=planet) >= 0.0)
        factor = None if azimuthal_factor is None else azimuthal_factor(r, lam)
        if factor is not None:
            light = light * factor
        part = slice(start, start + flat.size)
        if planetshine_at is not None:
            # The planet's light varies slowly, so one in _SHINE_STRIDE of each pixel's
            # points that carry optical depth stands for the pixel's covered weight.
            held = (tau > 0.0) & (weight > 0.0)
            rank = np.cumsum(held, axis=1) - 1
            chosen = held & (rank % _SHINE_STRIDE == 0)
            owner = np.nonzero(chosen)[0]
            light_chosen = _sample_planetshine(
                field,
                r[chosen],
                lam[chosen],
                tau[chosen],
                mu[chosen],
                law_of_item,
                planetshine_at,
                phase_angle=phase_angle,
            )
            if factor is not None:
                light_chosen = light_chosen * factor[chosen]
            picked = np.bincount(owner, weights=weight[chosen], minlength=flat.size)
            total = np.bincount(owner, weights=weight[chosen] * light_chosen, minlength=flat.size)
            mean = np.divide(total, picked, out=np.zeros(flat.size), where=picked > 0.0)
            shine[part] = mean * (weight * held).sum(axis=1)
        intensity[part] = (weight * light).sum(axis=1)
        opacity = weight * (1.0 - np.exp(-tau / mu))
        transmission[part] = 1.0 - opacity.sum(axis=1)
        # The pixel is as deep as the nearest point at which the opacity, summed from the
        # front, reaches a share of the pixel's total.  That is the material that an observer
        # sees first, and the sum does not depend on how finely the pixel is sampled.
        opaque = opacity.sum(axis=1, keepdims=True)
        points_depth = ring_los_depth(x, y, projection=projection)
        front = np.argsort(-points_depth, axis=1)
        summed = np.cumsum(np.take_along_axis(opacity, front, axis=1), axis=1)
        reached = np.argmax(summed >= _SLIVER_DEPTH_SHARE * opaque, axis=1)
        nearest = np.take_along_axis(points_depth, front, axis=1)[np.arange(flat.size), reached]
        los_depth[part] = np.where(opaque[:, 0] > 0.0, nearest, -np.inf)
        covered[part] = ((tau > 0.0) & (weight > 0.0)).any(axis=1)
    los_depth[~np.isfinite(los_depth)] = np.nan
    return SliverPixels(
        pixels,
        intensity,
        transmission,
        covered,
        None if planetshine_at is None else shine,
        los_depth,
    )
