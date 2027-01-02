"""Shared light direction and phase function for the simulator.

Every simulated body is lit by the scene's one Sun.  A body's own light direction
follows from the Sun's illumination and phase angles and from where the body stands
in the frame (see :func:`body_light`).  Both sides of the information boundary use it: the
image side's ellipsoid, mesh, and haze shading and the navigator side's predicted
bodies, so the rendered and the predicted bodies follow one illumination
convention.

The rings and the haze, both on the image side, use the one Henyey-Greenstein phase
function here, so a scattering asymmetry ``g`` means the same thing in both.

A scene may also set the planet whose sunlit disc lights the other bodies' surfaces.
:func:`planet_light` gives a body the direction and the phase angle of that planet as seen
from the body, and :func:`irradiance_table` gives the irradiance of a light of finite size
on a surface element against the element's normal.

Every function takes explicit angles and never reads a scene mapping.
"""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from spindoctor.support.types import NDArrayFloatType

__all__ = [
    'FramePlace',
    'IrradianceTable',
    'PlanetLight',
    'body_light',
    'camera_frame_light',
    'henyey_greenstein_phase',
    'illumination_vector',
    'in_plane_light_direction',
    'irradiance_table',
    'planet_light',
    'tilt_to_observer',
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
    turned = tilt_to_observer(
        sun, offset_v_px=offset_v_px, offset_u_px=offset_u_px, rad_per_px=rad_per_px, inverse=False
    )
    phase = math.acos(min(1.0, max(-1.0, float(turned[2]))))
    if math.hypot(float(turned[0]), float(turned[1])) < 1e-12:
        return float(sun_illumination_deg), math.degrees(phase)
    # The in-plane direction is (-cos(illumination), sin(illumination)) in (v, u).
    illumination = math.atan2(float(turned[1]), -float(turned[0]))
    return math.degrees(illumination) % 360.0, math.degrees(phase)


def tilt_to_observer(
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
        The turned vector: ``vector`` itself for a body on the boresight or with
        ``rad_per_px`` of 0, whose two frames are one.
    """
    if rad_per_px == 0.0 or (offset_v_px == 0.0 and offset_u_px == 0.0):
        return vector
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
    vector = tilt_to_observer(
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
    """

    illumination_angle: float
    phase_angle: float
    planet_phase_angle: float


def planet_light(
    sun_illumination_deg: float,
    sun_phase_deg: float,
    *,
    body: FramePlace,
    planet: FramePlace,
    planet_radius_km: float,
    rad_per_px: float,
) -> PlanetLight:
    """The direction and phase of a planet seen from a body.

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
    direction = tilt_to_observer(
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
    )


@dataclass(frozen=True, eq=False)
class IrradianceTable:
    """The irradiance of a light of finite size on a surface element, against its normal.

    The values lie on a grid of normals about the direction of the light's center:
    ``psi`` from that direction, in equal steps from 0 to pi, and ``phi`` about it, in
    equal steps from 0 to 2 pi, counted from ``across`` toward the cross product of
    ``center`` and ``across``.  Each value is the irradiance on the element over the
    largest irradiance on the grid, so the values lie between 0 and 1.  The light lies
    wholly below the horizon of an element whose ``psi`` reaches 90 degrees plus
    ``reach``.

    Parameters:
        center: The unit (v, u, z) direction toward the light's center.
        across: A unit (v, u, z) direction perpendicular to ``center``, where ``phi`` is 0.
        values: The values, one row per ``psi`` and one column per ``phi``.
        reach: The largest angle between ``center`` and a point of the light, in radians.

    Two tables with the same axes, reach, and values are equal and hash alike, so a body
    drawn twice in the same planet's light finds its drawing in the drawing caches, as a
    body drawn twice in the same sunlight does.
    """

    center: tuple[float, float, float]
    across: tuple[float, float, float]
    values: NDArrayFloatType
    reach: float

    def __eq__(self, other: object) -> bool:
        """Whether another table has the same axes, reach, and values."""
        if not isinstance(other, IrradianceTable):
            return NotImplemented
        return (
            self.center == other.center
            and self.across == other.across
            and self.reach == other.reach
            and bool(np.array_equal(self.values, other.values))
        )

    def __hash__(self) -> int:
        """A hash of the axes, the reach, and the values."""
        return hash((self.center, self.across, self.reach, self.values.tobytes()))

    def cosines(
        self, normal_v: NDArrayFloatType, normal_u: NDArrayFloatType, normal_z: NDArrayFloatType
    ) -> NDArrayFloatType:
        """The table's value at each normal, interpolated bilinearly in ``psi`` and ``phi``.

        A law shades a surface with these values as with a point source's incidence
        cosines, the largest irradiance standing for the point source's.  A normal's
        length scales its value, as it scales a point source's cosine, so a relief normal
        left unnormalized shades alike in both lights.

        Parameters:
            normal_v: V component of each normal.
            normal_u: U component of each normal.
            normal_z: Z (toward-observer) component of each normal.

        Returns:
            The values, 0 where the light lies wholly below the element's horizon.
        """
        center, across = self.center, self.across
        second = _cross(center, across)
        length = np.sqrt(normal_v * normal_v + normal_u * normal_u + normal_z * normal_z)
        cos_psi = (normal_v * center[0] + normal_u * center[1] + normal_z * center[2]) / length
        along = normal_v * across[0] + normal_u * across[1] + normal_z * across[2]
        side = normal_v * second[0] + normal_u * second[1] + normal_z * second[2]
        psi_count, phi_count = self.values.shape
        psi = np.arccos(np.clip(cos_psi, -1.0, 1.0))
        row = psi * ((psi_count - 1) / math.pi)
        column = np.mod(np.arctan2(side, along), 2.0 * math.pi) * (phi_count / (2.0 * math.pi))
        low_row = np.minimum(np.floor(row).astype(np.intp), psi_count - 2)
        row_weight = row - low_row
        low_column = np.floor(column).astype(np.intp)
        column_weight = column - low_column
        low_column %= phi_count
        high_column = (low_column + 1) % phi_count
        values = self.values
        near = values[low_row, low_column] * (1.0 - column_weight) + (
            values[low_row, high_column] * column_weight
        )
        far = values[low_row + 1, low_column] * (1.0 - column_weight) + (
            values[low_row + 1, high_column] * column_weight
        )
        # Between the last lit row and the first dark one, interpolation would carry light
        # past the horizon's reach.
        lit = psi < 0.5 * math.pi + self.reach
        value = (near * (1.0 - row_weight) + far * row_weight) * length
        return np.asarray(np.where(lit, value, 0.0), dtype=np.float64)

    def turned(
        self, *, offset_v_px: float, offset_u_px: float, rad_per_px: float, roll_deg: float
    ) -> 'IrradianceTable':
        """The same table for a body's observer frame, turned by the render's roll.

        Parameters:
            offset_v_px: The body center's offset from the frame center along v, in pixels.
            offset_u_px: The body center's offset from the frame center along u, in pixels.
            rad_per_px: The angle one frame pixel spans, in radians.
            roll_deg: The roll, in degrees, which turns the light's in-plane direction as
                it turns the Sun's: an illumination angle falls by ``roll_deg``.

        Returns:
            This table with its camera-frame axes turned into the body's observer frame,
            and then turned about z by the roll.
        """

        def turn(vector: tuple[float, float, float]) -> tuple[float, float, float]:
            v, u, z = tilt_to_observer(
                np.array(vector, dtype=np.float64),
                offset_v_px=offset_v_px,
                offset_u_px=offset_u_px,
                rad_per_px=rad_per_px,
                inverse=False,
            )
            cos_roll = math.cos(math.radians(roll_deg))
            sin_roll = math.sin(math.radians(roll_deg))
            return (
                float(v) * cos_roll - float(u) * sin_roll,
                float(v) * sin_roll + float(u) * cos_roll,
                float(z),
            )

        return IrradianceTable(
            center=turn(self.center),
            across=turn(self.across),
            values=self.values,
            reach=self.reach,
        )


def _cross(
    a: tuple[float, float, float], b: tuple[float, float, float]
) -> tuple[float, float, float]:
    """Return the cross product of two three-component vectors."""
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def irradiance_table(
    directions: NDArrayFloatType,
    weights: NDArrayFloatType,
    *,
    center: tuple[float, float, float],
    psi_count: int,
    phi_count: int,
) -> tuple[IrradianceTable, float] | None:
    """Tabulate the irradiance of a light given as samples of its directions.

    The irradiance on an element of unit normal ``n`` is the sum over the samples of
    ``weight * max(0, n . direction)``.  Where every sample lies above the element's
    horizon the sum is ``n`` dotted with the samples' weighted sum of directions, so only
    the rows of normals whose horizon can cut the light are summed sample by sample.

    Parameters:
        directions: The unit (v, u, z) direction of each sample, one row per sample.
        weights: Each sample's weight: its radiance over the Sun's irradiance, times its
            solid angle, over pi.
        center: The unit (v, u, z) direction of the light's center.
        psi_count: The number of table rows, from psi of 0 to pi; at least 2.
        phi_count: The number of table columns, over 2 pi of phi.

    Returns:
        The table and the largest irradiance on its grid, over the Sun's on an element
        facing the Sun; or None for a light without a sample of positive weight.
    """
    dir_v, dir_u, dir_z = directions[:, 0], directions[:, 1], directions[:, 2]
    if not bool(np.any(weights > 0.0)):
        return None
    toward = dir_v * center[0] + dir_u * center[1] + dir_z * center[2]
    # The axis least aligned with the center, made perpendicular to it.
    pick = int(np.argmin(np.abs(np.array(center))))
    axis = [0.0, 0.0, 0.0]
    axis[pick] = 1.0
    along_center = axis[pick] * center[pick]
    raw = tuple(axis[i] - along_center * center[i] for i in range(3))
    length = math.sqrt(sum(value * value for value in raw))
    across = (raw[0] / length, raw[1] / length, raw[2] / length)
    second = _cross(center, across)
    psi = np.linspace(0.0, math.pi, psi_count)
    phi = np.arange(phi_count) * (2.0 * math.pi / phi_count)
    # The largest angle from the center to a sample bounds the rows cut by the horizon.
    reach = math.acos(min(1.0, max(-1.0, float(np.min(toward)))))
    mean = (
        float(np.sum(weights * dir_v)),
        float(np.sum(weights * dir_u)),
        float(np.sum(weights * dir_z)),
    )
    values = np.zeros((psi_count, phi_count), dtype=np.float64)
    cos_phi, sin_phi = np.cos(phi), np.sin(phi)
    for index, angle in enumerate(psi):
        if angle >= 0.5 * math.pi + reach:
            break
        sin_psi, cos_psi = math.sin(angle), math.cos(angle)
        normals = [
            cos_psi * center[i] + sin_psi * (cos_phi * across[i] + sin_phi * second[i])
            for i in range(3)
        ]
        if angle <= 0.5 * math.pi - reach:
            values[index] = normals[0] * mean[0] + normals[1] * mean[1] + normals[2] * mean[2]
            continue
        dots = (
            normals[0][:, np.newaxis] * dir_v
            + normals[1][:, np.newaxis] * dir_u
            + normals[2][:, np.newaxis] * dir_z
        )
        values[index] = np.sum(np.maximum(dots, 0.0) * weights, axis=1)
    largest = float(np.max(values))
    table = IrradianceTable(center=center, across=across, values=values / largest, reach=reach)
    return table, largest
