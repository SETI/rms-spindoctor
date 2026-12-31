"""Shared light direction and phase function for the simulator.

Every simulated body is lit by the scene's one Sun.  A body's own light direction
follows from the Sun's illumination and phase angles and from where the body stands
in the frame (see :func:`body_light`).  Both sides of the information boundary use it: the
image side's ellipsoid, mesh, and haze shading and the navigator side's predicted
bodies, so the rendered and the predicted bodies follow one illumination
convention.

The rings and the haze, both on the image side, use the one Henyey-Greenstein phase
function here, so a scattering asymmetry ``g`` means the same thing in both.

A scene may also name the planet whose sunlit disc lights the other bodies' surfaces.
:func:`planet_light` gives a body the direction, the phase angle, and the angular size of
that planet as seen from the body, and :func:`extended_source_cosine` gives the incidence
cosine of a surface lit by a source of that size.

Every function takes explicit angles and never reads a scene mapping.
"""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from spindoctor.support.types import NDArrayFloatType

__all__ = [
    'FramePlace',
    'PlanetLight',
    'body_light',
    'camera_frame_light',
    'extended_source_cosine',
    'henyey_greenstein_phase',
    'illumination_vector',
    'in_plane_light_direction',
    'planet_light',
]


def body_light(
    sun_illumination_deg: float,
    sun_phase_deg: float,
    *,
    offset_v_px: float = 0.0,
    offset_u_px: float = 0.0,
    rad_per_px: float = 0.0,
) -> tuple[float, float]:
    """The light on a body, from the Sun and from where the body stands in the frame.

    The Sun is far enough away that its direction is the same everywhere in the scene;
    its angles are stated for a body on the boresight.  A body off the boresight sees
    the observer along a line tilted by its angular offset, so the Sun's angle to that
    line, its phase angle, differs from the boresight value, and its in-plane
    direction turns a little with it.  With ``rad_per_px`` of 0 (a scene in pixels, with
    no stated physical scale) the body stands on the boresight and takes the Sun's
    angles unchanged.

    Parameters:
        sun_illumination_deg: The Sun's image-plane direction on the boresight, in degrees.
        sun_phase_deg: The Sun's phase angle on the boresight, in degrees.
        offset_v_px: The body center's offset from the frame center along v, in pixels.
        offset_u_px: The body center's offset from the frame center along u, in pixels.
        rad_per_px: The angle one pixel subtends at the body, in radians.

    Returns:
        The body's illumination and phase angles, in degrees, in that order.
    """
    if rad_per_px == 0.0 or (offset_v_px == 0.0 and offset_u_px == 0.0):
        return float(sun_illumination_deg), float(sun_phase_deg)
    sun = np.array(
        illumination_vector(
            illumination_angle=math.radians(sun_illumination_deg),
            phase_angle=math.radians(sun_phase_deg),
        )
    )
    turned = _tilt_to_observer(
        sun, offset_v_px=offset_v_px, offset_u_px=offset_u_px, rad_per_px=rad_per_px, inverse=False
    )
    phase = math.acos(min(1.0, max(-1.0, float(turned[2]))))
    if math.hypot(float(turned[0]), float(turned[1])) < 1e-12:
        return float(sun_illumination_deg), math.degrees(phase)
    # The in-plane direction is (-cos(illumination), sin(illumination)) in (v, u).
    illumination = math.atan2(float(turned[1]), -float(turned[0]))
    return math.degrees(illumination) % 360.0, math.degrees(phase)


def _tilt_to_observer(
    vector: NDArray[np.float64],
    *,
    offset_v_px: float,
    offset_u_px: float,
    rad_per_px: float,
    inverse: bool,
) -> NDArray[np.float64]:
    """Turn a (v, u, z) vector between the camera frame and a body's observer frame.

    The body-to-observer line of a body off the boresight is tilted from the camera's z
    axis by the body's angular offset.  The observer frame has that line as its z axis.

    Parameters:
        vector: The vector, in (v, u, z) components.
        offset_v_px: The body center's offset from the frame center along v, in pixels.
        offset_u_px: The body center's offset from the frame center along u, in pixels.
        rad_per_px: The angle one pixel subtends at the body, in radians.
        inverse: False turns a camera-frame vector into the observer frame; True turns
            an observer-frame vector into the camera frame.

    Returns:
        The turned vector.
    """
    # The body-to-observer line, in the frame whose z axis is the boresight.
    to_observer = np.array(
        [-offset_v_px * rad_per_px, -offset_u_px * rad_per_px, 1.0], dtype=np.float64
    )
    to_observer /= np.linalg.norm(to_observer)
    # Turn that line onto z by the shortest rotation (Rodrigues' formula).
    axis = np.cross(to_observer, [0.0, 0.0, 1.0])
    sin_tilt = float(np.linalg.norm(axis))
    cos_tilt = float(to_observer[2])
    axis = axis / sin_tilt
    if inverse:
        sin_tilt = -sin_tilt
    return np.asarray(
        vector * cos_tilt
        + np.cross(axis, vector) * sin_tilt
        + axis
        * float(axis[0] * vector[0] + axis[1] * vector[1] + axis[2] * vector[2])
        * (1.0 - cos_tilt),
        dtype=np.float64,
    )


def camera_frame_light(
    illumination_deg: float,
    phase_deg: float,
    *,
    offset_v_px: float,
    offset_u_px: float,
    rad_per_px: float,
) -> tuple[float, float, float]:
    """The direction to a body's light in the camera frame, from its observer-frame light.

    This undoes the turn :func:`body_light` makes, for a geometry that works out the
    body's phase angle from the camera-frame direction itself: the phase angle found
    between the returned direction and the body's tilted body-to-observer line is
    ``phase_deg``.

    Parameters:
        illumination_deg: The body's illumination angle, in degrees, as :func:`body_light`
            gives it.
        phase_deg: The body's phase angle, in degrees, as :func:`body_light` gives it.
        offset_v_px: The body center's offset from the frame center along v, in pixels.
        offset_u_px: The body center's offset from the frame center along u, in pixels.
        rad_per_px: The angle one pixel subtends at the body, in radians.

    Returns:
        The (v, u, z) components of the unit direction, with z toward the camera.
    """
    vector = np.array(
        illumination_vector(
            illumination_angle=math.radians(illumination_deg),
            phase_angle=math.radians(phase_deg),
        )
    )
    if rad_per_px != 0.0 and (offset_v_px != 0.0 or offset_u_px != 0.0):
        vector = _tilt_to_observer(
            vector,
            offset_v_px=offset_v_px,
            offset_u_px=offset_u_px,
            rad_per_px=rad_per_px,
            inverse=True,
        )
    return float(vector[0]), float(vector[1]), float(vector[2])


def in_plane_light_direction(illumination_angle: float) -> tuple[float, float]:
    """The unit in-plane direction toward the light in image coordinates.

    Parameters:
        illumination_angle: In-plane light direction in radians; 0 is from the top
            of the image, pi/2 from the right.

    Returns:
        Tuple of (v, u) components.  The v component is negated because v
        increases downward.
    """
    return -math.cos(illumination_angle), math.sin(illumination_angle)


def illumination_vector(
    *, illumination_angle: float, phase_angle: float
) -> tuple[float, float, float]:
    """The unit body-to-sun direction in image coordinates.

    The in-plane direction comes from ``illumination_angle`` through
    :func:`in_plane_light_direction`.  The out-of-plane component encodes the
    phase angle -- the observer-body-sun angle: ``z = cos(phase_angle)`` so
    phase 0 (full) lights the visible face head-on and phase pi (new) lights
    it from behind, while the in-plane magnitude is ``sin(phase_angle)``.

    Parameters:
        illumination_angle: In-plane light direction in radians; 0 is from
            the top of the image, pi/2 from the right.
        phase_angle: Phase angle in radians; 0 is fully lit, pi is backlit.

    Returns:
        Tuple of (v, u, z) components of the unit illumination direction;
        z points toward the observer.
    """
    illum_v_2d, illum_u_2d = in_plane_light_direction(illumination_angle)

    illum_z = np.cos(phase_angle)
    illum_scale_2d = np.sin(phase_angle)
    illum_v_3d = illum_v_2d * illum_scale_2d
    illum_u_3d = illum_u_2d * illum_scale_2d

    # Normalize the 3D illumination direction (already unit up to rounding;
    # the guard covers a degenerate zero vector only).
    illum_mag = np.sqrt(illum_v_3d**2 + illum_u_3d**2 + illum_z**2)
    if illum_mag > 1e-10:
        illum_v_3d /= illum_mag
        illum_u_3d /= illum_mag
        illum_z_norm: float = illum_z / illum_mag
    else:
        illum_z_norm = 1.0  # Directly toward observer
    return float(illum_v_3d), float(illum_u_3d), float(illum_z_norm)


def henyey_greenstein_phase(
    g: float, phase_angle: float, *, denominator_floor: float = 0.0
) -> float:
    """The one-term Henyey-Greenstein phase function at a phase angle.

    ``P = (1 - g**2) / (1 + g**2 + 2*g*cos(phase))**1.5`` with the phase angle 0 at
    opposition.  Single scattering turns light through ``pi - phase``, so a negative
    ``g`` backscatters (bright at low phase) and a positive ``g`` forward-scatters
    (bright toward phase pi).  ``P`` is 1 at every phase when ``g`` is 0, so it is a
    pure angular modulation of the scattered light.

    Parameters:
        g: Asymmetry parameter, strictly inside (-1, 1).
        phase_angle: Phase angle in radians, [0, pi].
        denominator_floor: Smallest value the denominator may take.  With the
            default 0 the function grows without bound as ``|g|`` approaches 1 and
            divides by zero once the denominator vanishes, which happens at phase pi
            for ``g`` near 1 and at phase 0 for ``g`` near -1.

    Returns:
        The phase function value (positive).
    """
    cos_phase = math.cos(phase_angle)
    denominator = (1.0 + g * g + 2.0 * g * cos_phase) ** 1.5
    return float((1.0 - g * g) / max(denominator, denominator_floor))


@dataclass(frozen=True)
class FramePlace:
    """Where a body stands relative to the camera.

    Parameters:
        offset_v_px: The body center's offset from the frame center along v, in pixels.
        offset_u_px: The body center's offset from the frame center along u, in pixels.
        range_km: The body center's distance from the camera, in km.
    """

    offset_v_px: float
    offset_u_px: float
    range_km: float

    def position_km(self, rad_per_px: float) -> NDArray[np.float64]:
        """The body center's position in the camera frame.

        The camera is a pinhole whose focal length is one over ``rad_per_px`` pixels, so
        the body lies along the line through its pixel offset at its range.

        Parameters:
            rad_per_px: The angle one frame pixel spans, in radians.

        Returns:
            The (v, u, z) components in km, with z toward the camera.
        """
        line = np.array(
            [self.offset_v_px * rad_per_px, self.offset_u_px * rad_per_px, -1.0],
            dtype=np.float64,
        )
        return np.asarray(line * (self.range_km / float(np.linalg.norm(line))), dtype=np.float64)


@dataclass(frozen=True)
class PlanetLight:
    """A planet seen as a light source from a body.

    Parameters:
        illumination_angle: The image-plane direction of the planet from the body, in
            degrees, in the body's observer frame, as :func:`body_light` gives the Sun's.
        phase_angle: The planet-body-observer angle, in degrees.
        planet_phase_angle: The Sun-planet-body angle, in degrees: the planet's phase as
            the body sees it, 0 when the body sees the planet's sunlit face whole.
        angular_radius: The planet's angular radius seen from the body, in radians.
    """

    illumination_angle: float
    phase_angle: float
    planet_phase_angle: float
    angular_radius: float


def planet_light(
    sun_illumination_deg: float,
    sun_phase_deg: float,
    *,
    body: FramePlace,
    planet: FramePlace,
    planet_radius_km: float,
    rad_per_px: float,
) -> PlanetLight:
    """The direction, phase, and angular size of a planet seen from a body.

    Both centers stand where the camera puts them (:meth:`FramePlace.position_km`).  The
    planet's direction is turned into the body's observer frame as :func:`body_light`
    turns the Sun's, so its two angles mean what the Sun's mean for the same body.  The
    Sun is far enough away that its direction is the boresight body's everywhere.

    Parameters:
        sun_illumination_deg: The Sun's image-plane direction on the boresight, in
            degrees.
        sun_phase_deg: The Sun's phase angle on the boresight, in degrees.
        body: Where the lit body stands.
        planet: Where the planet stands.
        planet_radius_km: The planet's radius, in km.
        rad_per_px: The angle one frame pixel spans, in radians.

    Returns:
        The planet as the body sees it.

    Raises:
        ValueError: If the body's center lies within ``planet_radius_km`` of the planet's.
    """
    to_planet = planet.position_km(rad_per_px) - body.position_km(rad_per_px)
    distance = float(np.linalg.norm(to_planet))
    if distance <= planet_radius_km:
        raise ValueError(
            f'a body {distance:g} km from the center of a planet of radius '
            f'{planet_radius_km:g} km lies inside the planet'
        )
    direction = to_planet / distance
    sun = np.array(
        illumination_vector(
            illumination_angle=math.radians(sun_illumination_deg),
            phase_angle=math.radians(sun_phase_deg),
        )
    )
    cos_planet_phase = -sum(float(sun[axis] * direction[axis]) for axis in range(3))
    planet_phase = math.acos(min(1.0, max(-1.0, cos_planet_phase)))
    if body.offset_v_px != 0.0 or body.offset_u_px != 0.0:
        direction = _tilt_to_observer(
            direction,
            offset_v_px=body.offset_v_px,
            offset_u_px=body.offset_u_px,
            rad_per_px=rad_per_px,
            inverse=False,
        )
    phase = math.acos(min(1.0, max(-1.0, float(direction[2]))))
    # The in-plane direction is (-cos(illumination), sin(illumination)) in (v, u).
    illumination = math.atan2(float(direction[1]), -float(direction[0]))
    return PlanetLight(
        illumination_angle=math.degrees(illumination) % 360.0,
        phase_angle=math.degrees(phase),
        planet_phase_angle=math.degrees(planet_phase),
        angular_radius=math.asin(planet_radius_km / distance),
    )


def extended_source_cosine(
    cos_incidence: NDArrayFloatType, angular_radius: float
) -> NDArrayFloatType:
    """The incidence cosine of a surface lit by a uniformly bright sphere of finite size.

    The irradiance from a sphere of angular radius ``theta`` on a surface element whose
    normal lies ``psi`` from the sphere's center is the view factor of the sphere times
    its radiance.  While the whole sphere lies above the element's horizon (``psi`` at
    most 90 degrees minus ``theta``) the view factor is ``sin(theta)**2 cos(psi)``, as for
    a point source of the same flux.  While the horizon cuts the sphere it falls smoothly
    to 0 at ``psi`` of 90 degrees plus ``theta``, by the closed form of the configuration
    factor between a tilted planar element and a sphere.  The cosine returned is the view
    factor over ``sin(theta)**2``, so a law shades the surface with it as with a point
    source's.

    Parameters:
        cos_incidence: The cosine of the angle between each surface normal and the
            direction to the sphere's center.
        angular_radius: The sphere's angular radius, in radians, in (0, pi/2).

    Returns:
        The effective incidence cosine at each element, 0 where the sphere lies wholly
        below the horizon.
    """
    cos_psi = np.clip(cos_incidence, -1.0, 1.0)
    sin_theta = math.sin(angular_radius)
    cos_theta = math.cos(angular_radius)
    # Within the band the horizon cuts the sphere: |cos(psi)| < sin(theta).
    partial = np.abs(cos_psi) < sin_theta
    psi = np.arccos(np.where(partial, cos_psi, 0.0))
    sin_psi = np.sin(psi)
    # x is sqrt(H**2 - 1) and y is -x cot(psi), with H the distance over the radius.
    x = cos_theta / sin_theta
    y = np.clip(-x * np.where(partial, cos_psi, 0.0) / sin_psi, -1.0, 1.0)
    root = np.sqrt(1.0 - y * y)
    view = (
        sin_theta**2 * (np.where(partial, cos_psi, 0.0) * np.arccos(y) - x * sin_psi * root)
        + np.arctan(sin_psi * root / x)
    ) / math.pi
    return np.asarray(
        np.where(partial, view / sin_theta**2, np.maximum(cos_psi, 0.0)), dtype=np.float64
    )
