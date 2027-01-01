"""The sunlight reflected by a scene's planet onto the other bodies.

A scene's ``planet`` key gives the body whose sunlit disc lights the others, as a giant
planet lights its moons.  :func:`scene_planetshine` gives one body that light: the
planet's direction and phase seen from the body
(:func:`~spindoctor.sim.shared.lighting.planet_light`), and the planet's irradiance on a
surface element against the element's normal
(:class:`~spindoctor.sim.shared.lighting.IrradianceTable`).

The planet is sampled as the body's center sees it (:func:`planet_sky`).  It is a
spheroid that has the planet's own pole.  Its equatorial radius is the geometric mean of
its two equatorial semi-axes.  It is seen in perspective, so a near planet shows the body
less than a hemisphere, and each sample has its own incidence, emission, and phase angles.
Each sample takes the planet's I/F as drawn by the renderer, at the sample's own phase,
rounded to half a degree
(:func:`~spindoctor.sim.render.bodies.photometry.surface_reflectance`).  When the
scene's ring system circles the planet, its features cast their shadow on the planet: the
sunlight reaching a sample on the far side of the ring plane from the Sun is attenuated
by ``exp(-tau / mu0)``, ``tau`` the features' composed optical depth where the sample's
ray to the Sun crosses the ring plane and ``mu0`` the sine of the Sun's elevation above
that plane (:func:`~spindoctor.sim.render.rings.shadows.sun_transmission`).

The body renderers draw the body a second time with the planet as its light, at unit
albedo, and :func:`planetshine_surface` scales that drawing by the irradiance and by the
body's normal albedo at its phase to the planet.  An ellipsoid body takes the table's
value at each normal as its incidence cosine, and the terrain does not cast a shadow in
the planet's light.  A mesh body takes the planet as a point source at its center.  The
source's irradiance is the one on a surface facing that center.  The sum of the two
drawings is the body's surface.

The ``planet`` key is a truth key of the image side.  The navigator's predicted body is
lit by the Sun alone.

The module exists apart from the body renderers because three modules use it: the scene
composer, the ellipsoid placement, and the mesh placement.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from spindoctor.sim.instruments.passbands import effective_wavelength_nm, is_methane_band
from spindoctor.sim.render.bodies.photometry import (
    effective_normal_albedo,
    resolve_body_photometry,
    surface_reflectance,
)
from spindoctor.sim.render.rings.render import ring_tau_field
from spindoctor.sim.render.rings.shadows import RingSun, ring_plane_crossing, sun_transmission
from spindoctor.sim.render.stages import RenderGrid
from spindoctor.sim.scene.declare import declared_value
from spindoctor.sim.scene.fields import value_or
from spindoctor.sim.scene.idealized import IdealizedBody, ring_km_per_pixel
from spindoctor.sim.scene.truth import Scene, scene_readout
from spindoctor.sim.scene.truth_body import LitBody, Planetshine
from spindoctor.sim.scene.truth_ring import RingSystem, drawn_ring_system
from spindoctor.sim.shared.lighting import (
    FramePlace,
    illumination_vector,
    irradiance_table,
    planet_light,
    tilt_to_observer,
)
from spindoctor.sim.shared.ring_projection import (
    RingProjection,
    ring_camera_axes,
    ring_view_axes,
)
from spindoctor.support.types import NDArrayFloatType

__all__ = [
    'PlanetSky',
    'PlanetSpheroid',
    'planet_index',
    'planet_sky',
    'planetshine_surface',
    'scene_planetshine',
]

Vec3 = tuple[float, float, float]

# The sampling of the planet: directions along each side of the square that holds its
# disc, seen from the body.
_SAMPLES_ACROSS = 128
# The irradiance table's normals: rows from 0 to 180 degrees from the planet's center and
# columns about it, both in steps of 2 degrees.
_PSI_COUNT = 91
_PHI_COUNT = 180
# The rounding step of the samples' phase angles, in degrees, for the planet's photometry.
_PHASE_STEP_DEG = 0.5

Reflectance = Callable[[NDArrayFloatType, NDArrayFloatType, NDArrayFloatType], NDArrayFloatType]
"""The I/F of planet samples from their incidence and emission cosines and phase angles."""

RingTau = Callable[[NDArrayFloatType, NDArrayFloatType], NDArrayFloatType]
"""The rings' normal optical depth at ring-plane radii in km and longitudes in radians."""


@dataclass(frozen=True)
class PlanetSpheroid:
    """A planet's place, frame, and size, in the camera frame.

    Parameters:
        to_planet_km: The vector from the lit body's center to the planet's center, in
            (v, u, z) components in km.
        node_axis: The unit direction of the planet's equatorial axis at longitude 0, the
            ascending node of its ring plane.
        plane_axis: The unit equatorial direction at longitude 90 degrees.
        pole: The unit direction of the planet's north pole.
        equatorial_km: The equatorial radius, in km.
        polar_km: The polar radius, in km.
    """

    to_planet_km: Vec3
    node_axis: Vec3
    plane_axis: Vec3
    pole: Vec3
    equatorial_km: float
    polar_km: float


@dataclass(frozen=True)
class PlanetSky:
    """The planet's sunlit face sampled as the lit body's center sees it.

    Parameters:
        directions: The unit (v, u, z) direction of each sample in the camera frame, one
            row per sample.
        weights: Each sample's I/F times the sunlight's transmission through the rings
            times its solid angle, over pi.
    """

    directions: NDArrayFloatType
    weights: NDArrayFloatType


def planet_index(scene: Scene) -> int | None:
    """The position of the scene's lighting planet in its ``bodies`` list.

    Parameters:
        scene: The typed scene.

    Returns:
        The index of the body given by ``planet``, or None for a scene without the key.
    """
    if scene.planet is None:
        return None
    name = scene.planet.upper()
    return next(
        index
        for index, body in enumerate(scene.bodies or ())
        if body.name_at(index).upper() == name
    )


def scene_planetshine(
    scene: Scene,
    body_number: int,
    *,
    grid: RenderGrid,
    rad_per_px: float,
    roll_deg: float,
    filter_name: str | None,
) -> Planetshine | None:
    """The light of the scene's planet on one of its bodies.

    The Sun's direction is the boresight body's, as :func:`planet_light` takes it.

    Parameters:
        scene: The typed scene.
        body_number: The lit body's position in the scene's ``bodies`` list.
        grid: The render grid, on which the ring features are placed.
        rad_per_px: The angle one frame pixel spans, in radians.
        roll_deg: The render's roll, in degrees, which turns the planet's in-plane
            direction as it turns the Sun's.
        filter_name: The scene's filter, or None for the camera's clear filter.

    Returns:
        The planetshine, or None for a scene without a ``planet`` key, for the planet
        itself, and for a body that does not see any of the planet's sunlit face.
    """
    index = planet_index(scene)
    if index is None or index == body_number:
        return None
    bodies = scene.bodies or ()
    planet = replace(bodies[index], name=bodies[index].name_at(index))
    frame_shape = (scene.size_v, scene.size_u)
    sun = scene.sun
    sun_illumination = 0.0 if sun is None else float(value_or(sun.illumination_angle, 0.0))
    sun_phase = 0.0 if sun is None else float(value_or(sun.phase_angle, 0.0))
    body_place = bodies[body_number].frame_place(frame_shape)
    planet_place = bodies[index].frame_place(frame_shape)
    semi_a, semi_b, semi_c = planet.semi_axes_km()
    light = planet_light(
        sun_illumination,
        sun_phase,
        body=body_place,
        planet=planet_place,
        planet_radius_km=(semi_a * semi_b * semi_c) ** (1.0 / 3.0),
        rad_per_px=rad_per_px,
    )
    lit_planet = LitBody.lit(
        planet,
        illumination_angle=0.0,
        phase_angle=light.planet_phase_angle,
        photometry=resolve_body_photometry(
            planet,
            wavelength_nm=effective_wavelength_nm(scene.instrument, filter_name),
            methane_band=is_methane_band(scene.instrument, filter_name),
            instrument=scene.instrument,
            filter_name=filter_name,
        ),
        km_per_pixel=1.0,
    )
    to_planet = planet_place.position_km(rad_per_px) - body_place.position_km(rad_per_px)
    node_axis, plane_axis, pole = _planet_axes(scene, planet, planet_place, rad_per_px)
    sky = planet_sky(
        PlanetSpheroid(
            to_planet_km=(float(to_planet[0]), float(to_planet[1]), float(to_planet[2])),
            node_axis=node_axis,
            plane_axis=plane_axis,
            pole=pole,
            equatorial_km=math.sqrt(semi_b * semi_c),
            polar_km=semi_a,
        ),
        illumination_vector(
            illumination_angle=math.radians(sun_illumination),
            phase_angle=math.radians(sun_phase),
        ),
        reflectance=_planet_reflectance(lit_planet),
        ring_tau=_ring_tau(scene, grid, planet_name=planet.name or ''),
    )
    distance = float(np.linalg.norm(to_planet))
    tabulated = irradiance_table(
        sky.directions,
        sky.weights,
        center=(
            float(to_planet[0]) / distance,
            float(to_planet[1]) / distance,
            float(to_planet[2]) / distance,
        ),
        psi_count=_PSI_COUNT,
        phi_count=_PHI_COUNT,
    )
    if tabulated is None:
        return None
    table, irradiance = tabulated
    return Planetshine(
        light=replace(light, illumination_angle=light.illumination_angle - roll_deg),
        irradiance=irradiance,
        table=table.turned(
            offset_v_px=body_place.offset_v_px,
            offset_u_px=body_place.offset_u_px,
            rad_per_px=rad_per_px,
            roll_deg=roll_deg,
        ),
    )


def _planet_axes(
    scene: Scene, planet: IdealizedBody, place: FramePlace, rad_per_px: float
) -> tuple[Vec3, Vec3, Vec3]:
    """The planet's node axis, equatorial axis at 90 degrees, and pole, in the camera frame.

    The planet's sub-observer latitude tips its pole toward the observer, and its in-plane
    rotation turns it as a ring system's node angle does, by ``180 - rotation_z`` degrees.
    The axes are in the planet's observer frame and are turned into the camera frame.

    The planet of the scene's ring system takes the axes of the rings' pinhole view
    (:func:`~spindoctor.sim.shared.ring_projection.ring_camera_axes`), whose node angle is
    kept at the ring center's image.  Off the optical axis, these differ from the observer
    frame's by a turn about the line of sight
    (:func:`~spindoctor.sim.shared.ring_projection.ring_view_twist_deg`), the turn added
    by the renderer to the drawn planet's rotation.

    Parameters:
        scene: The typed scene.
        planet: The planet's scene entry.
        place: Where the planet stands.
        rad_per_px: The angle one frame pixel spans, in radians.

    Returns:
        The three unit axes in (v, u, z) components.
    """
    ring_system = _planet_ring_system(scene, planet_name=planet.name or '')
    if ring_system is not None:
        geometry = ring_system.geometry
        view_axes = ring_camera_axes(
            RingProjection(
                float(geometry.opening_deg_obs),
                float(declared_value(geometry, 'node_deg')),
                distance=1.0 / rad_per_px,
                axis_dv=place.offset_v_px,
                axis_du=place.offset_u_px,
            )
        )
        # Camera space is (u, v, k), with k along the optical axis, away from the camera.
        node, plane, pole = ((axis[1], axis[0], -axis[2]) for axis in view_axes)
        return node, plane, pole
    axes = ring_view_axes(
        RingProjection(
            float(value_or(planet.sub_observer_lat_deg, 0.0)),
            180.0 - float(value_or(planet.rotation_z, 0.0)),
        )
    )
    turned: list[Vec3] = []
    for p, q, w in axes:
        v, u, z = tilt_to_observer(
            np.array([-q, p, w], dtype=np.float64),
            offset_v_px=place.offset_v_px,
            offset_u_px=place.offset_u_px,
            rad_per_px=rad_per_px,
            inverse=True,
        )
        turned.append((float(v), float(u), float(z)))
    return turned[0], turned[1], turned[2]


def _planet_reflectance(planet: LitBody) -> Reflectance:
    """The planet's I/F at sample points, each at its own phase rounded to the step.

    Parameters:
        planet: The planet, lit, with its photometry resolved.

    Returns:
        The function of the samples' incidence and emission cosines and phase angles in
        radians.
    """

    def reflectance(
        cos_incidence: NDArrayFloatType, cos_emission: NDArrayFloatType, phase: NDArrayFloatType
    ) -> NDArrayFloatType:
        """The I/F of each sample."""
        steps = np.rint(np.degrees(phase) / _PHASE_STEP_DEG).astype(np.intp)
        result = np.zeros_like(cos_incidence)
        for step in np.unique(steps):
            chosen = steps == step
            result[chosen] = surface_reflectance(
                planet,
                cos_incidence[chosen],
                cos_emission[chosen],
                phase_angle=math.radians(float(step) * _PHASE_STEP_DEG),
            )
        return result

    return reflectance


def _planet_ring_system(scene: Scene, *, planet_name: str) -> RingSystem | None:
    """The scene's ring system when it circles the lighting planet.

    Parameters:
        scene: The typed scene.
        planet_name: The lighting planet's name.

    Returns:
        The ring system, or None when the scene's ring system does not circle the planet.
    """
    ring_system = scene.ring_system
    if (
        ring_system is None
        or ring_system.planet is None
        or ring_system.planet.upper() != planet_name.upper()
    ):
        return None
    return ring_system


def _ring_tau(scene: Scene, grid: RenderGrid, *, planet_name: str) -> RingTau | None:
    """The optical depth of the ring system that circles the lighting planet.

    Parameters:
        scene: The typed scene.
        grid: The render grid, on which the features are placed.
        planet_name: The lighting planet's name.

    Returns:
        The optical depth at ring-plane radii in km and longitudes in radians, or None
        when the scene's ring system does not circle the planet or has no feature.
    """
    ring_system = _planet_ring_system(scene, planet_name=planet_name)
    if ring_system is None:
        return None
    km_per_pixel = ring_km_per_pixel(scene, scene_readout(scene))
    field = ring_tau_field(
        drawn_ring_system(ring_system, random_seed=int(scene.random_seed)),
        grid=grid,
        km_per_pixel=km_per_pixel,
        epoch=float(declared_value(scene, 'ring_epoch')),
        time=value_or(scene.time_tdb, 0.0),
    )
    if field is None:
        return None

    def tau(radius_km: NDArrayFloatType, longitude: NDArrayFloatType) -> NDArrayFloatType:
        """The optical depth at ring-plane radii in km and longitudes in radians."""
        return field.tau(grid.to_render(radius_km / km_per_pixel), longitude)

    return tau


def planet_sky(
    planet: PlanetSpheroid,
    sun: Vec3,
    *,
    reflectance: Reflectance,
    ring_tau: RingTau | None,
    samples_across: int = _SAMPLES_ACROSS,
) -> PlanetSky:
    """Sample the planet's sunlit face as the lit body's center sees it.

    The directions lie on a square grid in the plane tangent to the direction of the
    planet's center, wide enough to hold the sphere of the equatorial radius.  Each
    direction's ray meets the spheroid at the nearer of its crossings, where the
    surface's incidence and emission cosines and its phase angle set the sample's I/F.

    Parameters:
        planet: The planet.
        sun: The unit (v, u, z) direction toward the Sun.
        reflectance: The planet's I/F at samples of given incidence and emission cosines
            and phase angles.
        ring_tau: The rings' normal optical depth in the planet's equatorial plane, or None
            for a planet without rings.
        samples_across: The number of directions along each side of the square.  The
            default is 128.

    Returns:
        The sunlit samples.
    """
    to_planet = np.array(planet.to_planet_km, dtype=np.float64)
    distance = float(np.linalg.norm(to_planet))
    center = to_planet / distance
    # The axis least aligned with the center, made perpendicular to it.
    pick = int(np.argmin(np.abs(center)))
    first = -center[pick] * center
    first[pick] += 1.0
    first /= np.linalg.norm(first)
    second = np.cross(center, first)
    half = math.tan(math.asin(min(1.0, planet.equatorial_km / distance))) * 1.01
    offsets = (np.arange(samples_across) + 0.5) * (2.0 * half / samples_across) - half
    x, y = (axis.ravel() for axis in np.meshgrid(offsets, offsets))
    solid_angle = (2.0 * half / samples_across) ** 2 / (1.0 + x * x + y * y) ** 1.5
    rays = [center[i] + x * first[i] + y * second[i] for i in range(3)]
    length = np.sqrt(rays[0] * rays[0] + rays[1] * rays[1] + rays[2] * rays[2])
    rays = [ray / length for ray in rays]
    axes = (planet.node_axis, planet.plane_axis, planet.pole)
    # The rays' origin, the body's center, and their directions in the planet's frame,
    # with the polar coordinate stretched so the spheroid is the sphere of the equatorial
    # radius.
    stretch = (1.0, 1.0, planet.equatorial_km / planet.polar_km)
    origin = [-float(sum(axes[k][i] * to_planet[i] for i in range(3))) for k in range(3)]
    along = [axes[k][0] * rays[0] + axes[k][1] * rays[1] + axes[k][2] * rays[2] for k in range(3)]
    leading = sum((along[k] * stretch[k]) ** 2 for k in range(3))
    half_middle = sum(along[k] * (origin[k] * stretch[k] ** 2) for k in range(3))
    constant = sum((origin[k] * stretch[k]) ** 2 for k in range(3)) - planet.equatorial_km**2
    discriminant = half_middle * half_middle - leading * constant
    hit = discriminant > 0.0
    depth = (-half_middle - np.sqrt(np.maximum(discriminant, 0.0))) / leading
    point = [origin[k] + depth * along[k] for k in range(3)]
    scale = (planet.equatorial_km**2, planet.equatorial_km**2, planet.polar_km**2)
    normal = [point[k] / scale[k] for k in range(3)]
    norm = np.sqrt(normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2])
    normal = [component / norm for component in normal]
    sun_ring = [float(sum(axes[k][i] * sun[i] for i in range(3))) for k in range(3)]
    cos_incidence = normal[0] * sun_ring[0] + normal[1] * sun_ring[1] + normal[2] * sun_ring[2]
    cos_emission = -(normal[0] * along[0] + normal[1] * along[1] + normal[2] * along[2])
    lit = hit & (cos_incidence > 0.0) & (cos_emission > 0.0)
    phase = np.arccos(np.clip(-(rays[0] * sun[0] + rays[1] * sun[1] + rays[2] * sun[2]), -1.0, 1.0))
    iof = reflectance(cos_incidence[lit], cos_emission[lit], phase[lit])
    if ring_tau is not None and sun_ring[2] != 0.0:
        ring_sun = RingSun(x=sun_ring[0], y=sun_ring[1], z=sun_ring[2])
        radius, longitude, crosses = ring_plane_crossing(
            point[0][lit], point[1][lit], point[2][lit], sun=ring_sun
        )
        transmission = np.ones_like(iof)
        transmission[crosses] = sun_transmission(
            ring_tau(radius[crosses], longitude[crosses]), mu0=ring_sun.mu0
        )
        iof = iof * transmission
    directions = np.stack([ray[lit] for ray in rays], axis=1)
    return PlanetSky(directions=directions, weights=iof * solid_angle[lit] / math.pi)


def planetshine_surface(
    intensity: NDArrayFloatType,
    body: LitBody,
    *,
    law: str | None = None,
    point_source: bool = False,
) -> NDArrayFloatType:
    """A body's drawing in its planet's light, scaled to the light reflected by the body.

    Parameters:
        intensity: The body drawn at unit albedo with the planet as its light: 1 where the
            surface faces a light of the Sun's irradiance head-on and is seen head-on at
            zero phase.  It is only read.
        body: The body, with its planetshine set.
        law: The law that shaded the drawing, or None for the body's own.
        point_source: True when the drawing takes the planet as a point source at its
            center, whose irradiance is the one on a surface facing that center
            (:attr:`~spindoctor.sim.scene.truth_body.Planetshine.facing_irradiance`).
            False when the drawing takes the table's values as its incidence cosines.

    Returns:
        The drawing times the planet's irradiance and the body's normal albedo at its
        phase to the planet
        (:func:`~spindoctor.sim.render.bodies.photometry.effective_normal_albedo`, with a
        sphere's disc mean).

    Raises:
        ValueError: If the body has no planetshine.
    """
    shine = body.planetshine
    if shine is None:
        raise ValueError(f'body {body.name!r} has no planetshine')
    albedo = effective_normal_albedo(
        body, phase_angle=math.radians(shine.light.phase_angle), law=law
    )
    irradiance = shine.facing_irradiance if point_source else shine.irradiance
    return np.asarray(intensity * (irradiance * albedo), dtype=np.float64)
