"""The sunlight a scene's planet reflects onto the other bodies.

A scene's ``planet`` key gives the body whose sunlit disc lights the others, as a giant
planet lights its moons.  :func:`scene_planetshine` gives one body that light: the
planet's direction, phase, and angular size seen from the body
(:func:`~spindoctor.sim.shared.lighting.planet_light`), and its irradiance.  The
irradiance is the mean I/F of the planet's disc at the planet's phase seen from the body,
as the renderer draws the planet
(:func:`~spindoctor.sim.render.bodies.photometry.disc_reflectance`), times the solid
angle term ``sin(theta)**2``, with ``theta`` the planet's angular radius.  The planet's
radius is the geometric mean of its semi-axes, the radius of the sphere of its volume.

The body renderers draw the body a second time with the planet as its light, at unit
albedo, and :func:`planetshine_surface` scales that drawing by the irradiance and by the
body's normal albedo at its phase to the planet.  The planet is a uniformly bright sphere:
the incidence cosine is that of an extended source
(:func:`~spindoctor.sim.shared.lighting.extended_source_cosine`), and the terrain does not
cast a shadow in its light.  The sum of the two drawings is the body's surface.

These are truth keys of the image side: the navigator's predicted body takes the Sun
alone.
The module exists apart from the body renderers because three of them use it (the scene
composer, the ellipsoid placement, and the mesh placement).
"""

import math
from dataclasses import replace

import numpy as np

from spindoctor.sim.instruments.passbands import effective_wavelength_nm, is_methane_band
from spindoctor.sim.render.bodies.photometry import (
    disc_reflectance,
    effective_normal_albedo,
    resolve_body_photometry,
)
from spindoctor.sim.scene.fields import value_or
from spindoctor.sim.scene.truth import Scene
from spindoctor.sim.scene.truth_body import LitBody, Planetshine
from spindoctor.sim.shared.lighting import planet_light
from spindoctor.support.types import NDArrayFloatType

__all__ = [
    'planet_index',
    'planetshine_surface',
    'scene_planetshine',
]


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
    rad_per_px: float,
    roll_deg: float,
    filter_name: str | None,
) -> Planetshine | None:
    """The light of the scene's planet on one of its bodies.

    Parameters:
        scene: The typed scene.
        body_number: The lit body's position in the scene's ``bodies`` list.
        rad_per_px: The angle one frame pixel spans, in radians.
        roll_deg: The render's roll, in degrees, which turns the planet's in-plane
            direction as it turns the Sun's.
        filter_name: The scene's filter, or None for the camera's clear filter.

    Returns:
        The planetshine, or None for a scene without a ``planet`` key and for the planet
        itself.
    """
    index = planet_index(scene)
    if index is None or index == body_number:
        return None
    bodies = scene.bodies or ()
    planet = replace(bodies[index], name=bodies[index].name_at(index))
    frame_shape = (scene.size_v, scene.size_u)
    sun = scene.sun
    radius_km = math.prod(planet.semi_axes_km()) ** (1.0 / 3.0)
    light = planet_light(
        0.0 if sun is None else float(value_or(sun.illumination_angle, 0.0)),
        0.0 if sun is None else float(value_or(sun.phase_angle, 0.0)),
        body=bodies[body_number].frame_place(frame_shape),
        planet=bodies[index].frame_place(frame_shape),
        planet_radius_km=radius_km,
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
    reflectance = disc_reflectance(lit_planet, phase_angle=math.radians(light.planet_phase_angle))
    return Planetshine(
        light=replace(light, illumination_angle=light.illumination_angle - roll_deg),
        irradiance=reflectance * math.sin(light.angular_radius) ** 2,
    )


def planetshine_surface(
    intensity: NDArrayFloatType, body: LitBody, *, law: str | None = None
) -> NDArrayFloatType:
    """A body's drawing in its planet's light, scaled to the light the body reflects.

    Parameters:
        intensity: The body drawn at unit albedo with the planet as its light: 1 where the
            surface faces a light of the Sun's irradiance head-on and is seen head-on at
            zero phase.  It is only read.
        body: The body, with its planetshine set.
        law: The law that shaded the drawing, or None for the body's own.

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
        raise ValueError(f'body {body.name!r} takes no planetshine')
    albedo = effective_normal_albedo(
        body, phase_angle=math.radians(shine.light.phase_angle), law=law
    )
    return np.asarray(intensity * (shine.irradiance * albedo), dtype=np.float64)
