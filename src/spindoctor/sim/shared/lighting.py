"""Shared light direction and phase function for the simulator.

Every simulated body is lit by the scene's one Sun.  A body's own light direction
follows from the Sun's illumination and phase angles and from where the body stands
in the frame (see :func:`body_light`).  Both sides of the information boundary use it: the
image side's ellipsoid, mesh, and haze shading and the navigator side's predicted
bodies, so the rendered and the predicted bodies follow one illumination
convention.

The rings and the haze, both on the image side, use the one Henyey-Greenstein phase
function here, so a scattering asymmetry ``g`` means the same thing in both.

Every function takes explicit angles in radians and never reads a scene mapping.
"""

import functools
import math
from collections.abc import Sequence
from typing import TypeVar

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import quad

#: A phase angle in radians: one value or an array of them.
PhaseAngle = TypeVar('PhaseAngle', float, NDArray[np.float64])

__all__ = [
    'D68_PHASE_TERMS',
    'G_RING_PHASE_TERMS',
    'PhaseAngle',
    'body_light',
    'camera_frame_light',
    'henyey_greenstein_phase',
    'illumination_vector',
    'in_plane_light_direction',
    'multi_term_phase',
    'power_law_phase',
]

#: The three Henyey-Greenstein terms ``(g, weight)`` that Hedman and Stark (2015, ApJ 811, 67,
#: Table 7, the three-component fit of the G ring) fit to the G ring's measured scattering
#: function.  The weights sum to 1.  The G ring is a dusty ring seen at scattering angles from
#: 170 to 0.5 degrees, with a strong forward-scattering peak that one term cannot fit.
G_RING_PHASE_TERMS: tuple[tuple[float, float], ...] = (
    (0.995, 0.643),
    (0.665, 0.176),
    (0.035, 0.181),
)

#: The same fit for the D68 ringlet (Hedman and Stark 2015, Table 7).  The weights sum to 1.
D68_PHASE_TERMS: tuple[tuple[float, float], ...] = (
    (0.995, 0.754),
    (0.585, 0.151),
    (0.005, 0.095),
)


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
        illum_z_norm = illum_z / illum_mag
    else:
        illum_z_norm = 1.0  # Directly toward observer
    return float(illum_v_3d), float(illum_u_3d), float(illum_z_norm)


def henyey_greenstein_phase(
    g: float, phase_angle: PhaseAngle, *, denominator_floor: float = 0.0
) -> PhaseAngle:
    """The one-term Henyey-Greenstein phase function at a phase angle.

    ``P = (1 - g**2) / (1 + g**2 + 2*g*cos(phase))**1.5`` with the phase angle 0 at
    opposition.  Single scattering turns light through ``pi - phase``, so a negative
    ``g`` backscatters (bright at low phase) and a positive ``g`` forward-scatters
    (bright toward phase pi).  ``P`` is 1 at every phase when ``g`` is 0, so it is a
    pure angular modulation of the scattered light.

    Parameters:
        g: Asymmetry parameter, strictly inside (-1, 1).
        phase_angle: Phase angle in radians, [0, pi]; one value or an array.
        denominator_floor: Smallest value the denominator may take.  With the
            default 0 the function grows without bound as ``|g|`` approaches 1 and
            divides by zero once the denominator vanishes, which happens at phase pi
            for ``g`` near 1 and at phase 0 for ``g`` near -1.

    Returns:
        The phase function value (positive), of the shape of ``phase_angle``.
    """
    # ``1 + g**2 + 2*g*cos(phase)`` is written as a square plus a nonnegative term so that
    # it keeps its precision where it nearly vanishes (``g`` near 1 at phase pi, or near
    # -1 at phase 0).
    half = 0.5 * phase_angle
    if g >= 0.0:
        base = (1.0 - g) ** 2 + 4.0 * g * np.cos(half) ** 2
    else:
        base = (1.0 + g) ** 2 - 4.0 * g * np.sin(half) ** 2
    return (1.0 - g * g) / np.maximum(base**1.5, denominator_floor)  # type: ignore[no-any-return]


def multi_term_phase(terms: Sequence[tuple[float, float]], phase_angle: PhaseAngle) -> PhaseAngle:
    """The weighted sum of Henyey-Greenstein phase functions at a phase angle.

    ``P = sum(w_i * P_HG(g_i, phase))``, the form of Hedman and Stark (2015, ApJ 811, 67,
    their Eq. 3) without its ``1 / (4 pi)``.  With weights that sum to 1 the mean of ``P``
    over the sphere is 1, as for :func:`henyey_greenstein_phase`.  Their scattering angle
    is ``pi - phase``.

    Parameters:
        terms: The ``(g, weight)`` pairs, each ``g`` strictly inside (-1, 1).
        phase_angle: Phase angle in radians, [0, pi]; one value or an array.

    Returns:
        The phase function value (positive), of the shape of ``phase_angle``.
    """
    return sum(w * henyey_greenstein_phase(g, phase_angle) for g, w in terms)  # type: ignore[return-value]


@functools.cache
def _power_law_norm(n: float) -> float:
    """The constant ``c_n`` that makes the power-law phase function average to 1 over a sphere.

    Parameters:
        n: The power-law index.

    Returns:
        ``2 / integral(x**n * sin(x), x = 0 to pi)``.  With it ``c_n * (pi - alpha)**n`` has
        the mean 1 over 4 pi steradians.
    """
    integral, _error = quad(lambda x: x**n * math.sin(x), 0.0, math.pi, epsabs=0.0, epsrel=1e-12)
    return float(2.0 / integral)


def power_law_phase(n: float, phase_angle: PhaseAngle) -> PhaseAngle:
    """The power-law phase function of the main rings at a phase angle.

    ``P = c_n * (pi - phase)**n``, the empirical form of Poulet et al. (2000, Icarus 145,
    147-165, Eq. 9), who took it from Ockert et al. (1987).  ``c_n`` normalizes the integral
    of ``P`` over 4 pi steradians to 4 pi.  ``P`` then has the mean 1 over the sphere, as
    :func:`henyey_greenstein_phase` does.  The phase angle is 0 at opposition, where ``P``
    is largest.  A larger ``n`` is a steeper backscatter.  Poulet et al. fit ``n = 1.8``
    to the B ring.  With the single-scattering albedo 0.55 it gives the B ring's geometric
    albedo of about 0.42.

    Parameters:
        n: The power-law index, positive.
        phase_angle: Phase angle in radians, [0, pi]; one value or an array.

    Returns:
        The phase function value (nonnegative), of the shape of ``phase_angle``.
    """
    return _power_law_norm(n) * (math.pi - phase_angle) ** n  # type: ignore[no-any-return]
