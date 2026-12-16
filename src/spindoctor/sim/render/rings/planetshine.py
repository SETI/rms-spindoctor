"""Sunlight that the planet reflects onto its rings.

The rings are lit by the Sun and also by the planet, whose lit disc is a large extended
source seen from the rings.  On the face of the rings turned away from the Sun, near the
planet, that light can outweigh the sunlight that diffuses through the rings.  Inside
the planet's shadow it is the only light that the rings have.

**The source.** The planet is a sphere of its equatorial radius ``R``, centered on the
ring plane's origin. A ring point at radius ``r`` sees the planet as a disc of angular
radius ``asin(R / r)``, centered on the direction to the planet's center. That direction
lies in the ring plane. The disc is half above the plane and half below it. The planet
lights the north face from its northern half and the south face from its southern half.
The disc is divided into :data:`N_ELEMENTS` elements of equal solid angle. The ray from
the ring point through an element meets the sphere at a surface point whose normal ``n``
gives the Sun's incidence there, ``mu0_p = n . sun`` where positive.  The surface is a
Lambert surface of the planet's Lambert coefficient ``A``
(:attr:`~spindoctor.sim.render.rings.shadows.RingPlanet.albedo`).  The element has the I/F
``A * mu0_p``.  A planet's night side is dark.  A point in the planet's shadow is
a point from which no sunlit part of a sphere is in view.  The shadow stays dark in this
light.  The rings beside the shadow and the rings on the face that the Sun does not light
receive it.

**The rings' response.**  An element of solid angle ``dOmega`` and I/F ``L`` lights the
rings like a Sun of strength ``L * dOmega / pi``, in the element's direction.  The ring
responds to it by the single-scattering forms of the Sun's light
(:func:`~spindoctor.sim.render.rings.photometry.ring_scattering_factor`), reflected
where the observer sees the face that the element lights and diffusely transmitted where
the observer sees the other.  The phase angle of each element is the angle between its
direction and the direction to the observer.  The phase function of
a pixel is the mean of its features' phase functions, weighted by the share of the
pixel's optical depth that each supplies, and tabulated over phase.

The planet's shape is a sphere here and its own shadow on the ring is not involved, since
the planet's lit disc is what lights the ring.  The rings' shadow on the planet and the
light that the rings scatter back to the planet are left out.  So is the dependence of the
planet's phase function on the angle at which a ring point sees the surface: the surface
is Lambert, where a body drawn in an image follows the photometric law of its own scene.
"""

import math
from dataclasses import dataclass

import numpy as np

from spindoctor.sim.render.rings.photometry import feature_phase, ring_scattering_factor
from spindoctor.sim.render.rings.shadows import RingFrame, RingPlanet, RingSun
from spindoctor.sim.scene.declare import declared_value
from spindoctor.sim.scene.truth_ring import RingFeatureEntry
from spindoctor.support.types import NDArrayFloatType, NDArrayIntType

__all__ = [
    'N_ELEMENTS',
    'FeatureResponse',
    'planetshine_intensity',
]

#: The number of equal-solid-angle elements that the planet's disc is divided into.
N_ELEMENTS = 48
# The number of ring points evaluated at once.  It bounds the temporaries.
_CHUNK = 32768
# The phase angles, in radians, that the phase function is tabulated at.
_PHASE_GRID = np.linspace(0.0, math.pi, 1441)
# The angle that successive elements turn by around the disc's center.
_GOLDEN_ANGLE = math.pi * (3.0 - math.sqrt(5.0))


@dataclass(frozen=True)
class FeatureResponse:
    """The share of each pixel's optical depth that one albedo, phase law, and inclination supply.

    Parameters:
        feature: A feature that has the albedo and the phase law.
        inclination: The sine of the least elevation of the plane the features are drawn at.
            The planet's light reaches them at that elevation and above.
        pixels: The flat grid indices, ascending and distinct, of the pixels that the law
            supplies any of.
        weight: At each of those pixels, the share of the pixel's optical depth that the
            features of this albedo and phase law supply, times their brightness.  The share
            is 0 at every other pixel.
    """

    feature: RingFeatureEntry
    inclination: float
    pixels: NDArrayIntType
    weight: NDArrayFloatType


def _share_at(response: FeatureResponse, pixels: NDArrayIntType) -> NDArrayFloatType:
    """Return a law's share at some flat grid indices, 0 where it supplies none.

    Parameters:
        response: The law's shares.
        pixels: The flat grid indices to read.

    Returns:
        The share at each index.
    """
    if response.pixels.size == 0:
        return np.zeros(pixels.shape)
    where = np.minimum(np.searchsorted(response.pixels, pixels), response.pixels.size - 1)
    found = response.pixels[where] == pixels
    return np.where(found, response.weight[where], 0.0)


def planetshine_intensity(
    tau: NDArrayFloatType,
    transmission: NDArrayFloatType,
    *,
    r: NDArrayFloatType,
    lam: NDArrayFloatType,
    mu: float | NDArrayFloatType,
    sun: RingSun,
    frame: RingFrame,
    planet: RingPlanet,
    responses: list[FeatureResponse],
    observer_elevation_sign: float,
) -> NDArrayFloatType:
    """Return the intensity that the light of the planet gives each ring pixel.

    A pixel that a ring boundary cuts is evaluated at the optical depth that gives its
    integrated transmission, ``-mu * ln(T)``.  That optical depth is the pixel's own where
    no boundary cuts it.

    Parameters:
        tau: The composed optical depth at each pixel center.
        transmission: The pixel's integrated transmission, ``exp(-tau / mu)`` where no
            boundary cuts it.
        r: The ring-plane radius of each pixel, in the planet's unit.
        lam: The ring-plane longitude of each pixel, in radians.
        mu: The viewing cosine, one value or one per pixel.
        sun: The Sun's direction in the ring frame.
        frame: The ring frame that gives the direction to the observer.
        planet: The planet, in the unit of ``r``.
        responses: The albedo and phase law of each part of the plane, with the share of
            each pixel that the part supplies.  A pixel's response is the sum of the parts'.
        observer_elevation_sign: 1 where the observer is north of the ring plane and -1
            where it is south.

    Returns:
        The intensity at each pixel, zero at pixels without ring material and at pixels
        inside the planet.
    """
    result = np.zeros_like(tau)
    radius = planet.shape.equatorial_radius
    mu_array = np.broadcast_to(np.asarray(mu, dtype=np.float64), tau.shape)
    with np.errstate(divide='ignore'):
        effective = np.where(transmission > 0.0, -mu_array * np.log(transmission), tau)
    pixels = np.flatnonzero((effective > 0.0) & np.isfinite(r) & (r > radius))
    if pixels.size == 0:
        return result
    laws = [
        (
            float(declared_value(response.feature, 'albedo')) / 4.0,
            np.array([feature_phase(response.feature, float(angle)) for angle in _PHASE_GRID]),
            response,
        )
        for response in responses
    ]
    observer = frame.to_ring((0.0, 0.0, 1.0))
    fraction = (np.arange(N_ELEMENTS) + 0.5) / N_ELEMENTS
    turn = np.arange(N_ELEMENTS) * _GOLDEN_ANGLE
    cos_turn, sin_turn = np.cos(turn), np.sin(turn)
    for start in range(0, pixels.size, _CHUNK):
        chosen = pixels[start : start + _CHUNK]
        radii = r.flat[chosen]
        cos_lam, sin_lam = np.cos(lam.flat[chosen]), np.sin(lam.flat[chosen])
        # The disc's angular radius has cosine ``cos_edge``.  The elements share its
        # solid angle equally.
        cos_edge = np.sqrt(1.0 - (radius / radii) ** 2)
        cos_rho = 1.0 - (1.0 - cos_edge)[:, np.newaxis] * fraction
        sin_rho = np.sqrt(1.0 - cos_rho * cos_rho)
        # The element's direction is cos(rho) toward the planet's center plus sin(rho) at
        # the angle ``turn`` from the in-plane perpendicular toward the pole.
        across = sin_rho * cos_turn
        dir_x = -cos_lam[:, np.newaxis] * cos_rho - sin_lam[:, np.newaxis] * across
        dir_y = -sin_lam[:, np.newaxis] * cos_rho + cos_lam[:, np.newaxis] * across
        dir_z = sin_rho * sin_turn
        # The ray from the ring point meets the sphere at its near side.
        along = radii[:, np.newaxis] * (
            cos_lam[:, np.newaxis] * dir_x + sin_lam[:, np.newaxis] * dir_y
        )
        gap = along * along - (radii * radii - radius * radius)[:, np.newaxis]
        length = -along - np.sqrt(np.maximum(gap, 0.0))
        hit_x = radii[:, np.newaxis] * cos_lam[:, np.newaxis] + length * dir_x
        hit_y = radii[:, np.newaxis] * sin_lam[:, np.newaxis] + length * dir_y
        hit_z = length * dir_z
        incidence = (hit_x * sun.x + hit_y * sun.y + hit_z * sun.z) / radius
        surface = np.maximum(incidence, 0.0) * planet.albedo
        # Each element lights the rings like a Sun of the strength I/F * dOmega / pi.
        strength = 2.0 * (1.0 - cos_edge)[:, np.newaxis] / N_ELEMENTS * surface
        cos_phase = np.clip(dir_x * observer[0] + dir_y * observer[1] + dir_z * observer[2], -1, 1)
        angle = np.arccos(cos_phase)
        # The ring's response at each element: the albedo and phase of the features at this
        # pixel, weighted by their shares of it.  Features of one inclination share a plane,
        # so each inclination sums its own response.
        phases: dict[float, NDArrayFloatType] = {}
        for albedo_over_4, table, response in laws:
            phase = phases.setdefault(response.inclination, np.zeros_like(angle))
            phase += (
                albedo_over_4
                * _share_at(response, chosen)[:, np.newaxis]
                * np.interp(angle, _PHASE_GRID, table)
            )
        elevation = np.abs(dir_z)
        view = mu_array.flat[chosen][:, np.newaxis]
        total = np.zeros(chosen.size)
        for inclination, phase in phases.items():
            cosine = np.maximum(elevation, inclination)
            lit = (np.sign(dir_z) == observer_elevation_sign) | (elevation < inclination)
            factor = ring_scattering_factor(
                effective.flat[chosen][:, np.newaxis], view, cosine, lit
            )
            total += np.sum(strength * phase * factor, axis=1)
        result.flat[chosen] = total
    return result
    laws = [
        (
            float(declared_value(response.feature, 'albedo')) / 4.0,
            np.array([feature_phase(response.feature, float(angle)) for angle in _PHASE_GRID]),
            response,
        )
        for response in responses
    ]
    observer = frame.to_ring((0.0, 0.0, 1.0))
    fraction = (np.arange(N_ELEMENTS) + 0.5) / N_ELEMENTS
    turn = np.arange(N_ELEMENTS) * _GOLDEN_ANGLE
    cos_turn, sin_turn = np.cos(turn), np.sin(turn)
    for start in range(0, pixels.size, _CHUNK):
        chosen = pixels[start : start + _CHUNK]
        radii = r.flat[chosen]
        cos_lam, sin_lam = np.cos(lam.flat[chosen]), np.sin(lam.flat[chosen])
        # The disc's angular radius has cosine ``cos_edge``.  The elements share its
        # solid angle equally.
        cos_edge = np.sqrt(1.0 - (radius / radii) ** 2)
        cos_rho = 1.0 - (1.0 - cos_edge)[:, np.newaxis] * fraction
        sin_rho = np.sqrt(1.0 - cos_rho * cos_rho)
        # The element's direction is cos(rho) toward the planet's center plus sin(rho) at
        # the angle ``turn`` from the in-plane perpendicular toward the pole.
        across = sin_rho * cos_turn
        dir_x = -cos_lam[:, np.newaxis] * cos_rho - sin_lam[:, np.newaxis] * across
        dir_y = -sin_lam[:, np.newaxis] * cos_rho + cos_lam[:, np.newaxis] * across
        dir_z = sin_rho * sin_turn
        # The ray from the ring point meets the sphere at its near side.
        along = radii[:, np.newaxis] * (
            cos_lam[:, np.newaxis] * dir_x + sin_lam[:, np.newaxis] * dir_y
        )
        gap = along * along - (radii * radii - radius * radius)[:, np.newaxis]
        length = -along - np.sqrt(np.maximum(gap, 0.0))
        hit_x = radii[:, np.newaxis] * cos_lam[:, np.newaxis] + length * dir_x
        hit_y = radii[:, np.newaxis] * sin_lam[:, np.newaxis] + length * dir_y
        hit_z = length * dir_z
        incidence = (hit_x * sun.x + hit_y * sun.y + hit_z * sun.z) / radius
        surface = np.maximum(incidence, 0.0) * planet.albedo
        # Each element lights the rings like a Sun of the strength I/F * dOmega / pi.
        strength = 2.0 * (1.0 - cos_edge)[:, np.newaxis] / N_ELEMENTS * surface
        cos_phase = np.clip(dir_x * observer[0] + dir_y * observer[1] + dir_z * observer[2], -1, 1)
        angle = np.arccos(cos_phase)
        # The ring's response at each element: the albedo and phase of the features at this
        # pixel, weighted by their shares of it.
        phase = np.zeros_like(angle)
        for albedo_over_4, table, response in laws:
            phase += (
                albedo_over_4
                * _share_at(response, chosen)[:, np.newaxis]
                * np.interp(angle, _PHASE_GRID, table)
            )
        elevation = np.abs(dir_z)
        cosine = np.maximum(elevation, inclination)
        lit = (np.sign(dir_z) == observer_elevation_sign) | (elevation < inclination)
        view = mu_array.flat[chosen][:, np.newaxis]
        factor = ring_scattering_factor(effective.flat[chosen][:, np.newaxis], view, cosine, lit)
        result.flat[chosen] = np.sum(strength * phase * factor, axis=1)
    return result
