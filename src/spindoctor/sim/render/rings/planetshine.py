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
gives the Sun's incidence there, ``mu0_p = n . sun`` where positive, and the emission
toward the ring point, ``mu_p = -n . d`` for the element's direction ``d``.  The angle
between the Sun and ``-d`` is the phase at which the ring point sees that surface point.
The element has the I/F of the planet's surface
(:attr:`~spindoctor.sim.render.rings.shadows.RingPlanet.surface`) at those cosines and
that phase: for a scene planet, the law and exponent with which its disc is drawn, and the
coefficient with which its disc would be drawn at that phase.  Saturn's measured Minnaert
law is therefore ``K(alpha_p) * mu0_p**0.85 * mu_p**-0.15``, with the coefficient of its
measured curve at the element's own phase, which runs from near 0 to near 180 degrees over
the ring points of one scene while the scene's own phase is one value.  Read at the
scene's phase instead, the coefficient would brighten the median ring pixel's planetshine
on ``saturn_rings_wac`` (phase 30 degrees) by 4%, would give the pixels beside the
planet's shadow, which see only its high-phase crescent, 0.22 times their planetshine, and
would dim the planetshine on ``keeler_gap_unlit_ansa`` (phase 82 degrees) by 3.5%.  A
planet's night side is dark.  A point in the planet's shadow is a point from which no
sunlit part of a sphere is in view. The shadow stays dark in this light.  The rings beside
the shadow and the rings on the face that the Sun does not light receive it.

**The rings' response.**  An element of solid angle ``dOmega`` and I/F ``L`` lights the
rings like a Sun of strength ``L * dOmega / pi``, in the element's direction.  The ring
responds to it by the single-scattering forms of the Sun's light
(:func:`~spindoctor.sim.render.rings.photometry.ring_scattering_factor`), reflected
where the observer sees the face that the element lights and diffusely transmitted where
the observer sees the other.  The phase angle of each element is the angle between its
direction and the direction to the observer.  The phase function of
a pixel is the mean of its features' phase functions, weighted by the share of the
pixel's optical depth that each supplies, and evaluated at each element's own phase angle.

The planet's shape is a sphere here and its own shadow on the ring is not involved, since
the planet's lit disc is what lights the ring.  The rings' shadow on the planet and the
light that the rings scatter back to the planet are left out.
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

#: The number of equal-solid-angle elements into which the planet's disc is divided.
N_ELEMENTS = 48
# The number of ring points evaluated at once.  It bounds the temporaries.
_CHUNK = 2048
# The angle by which successive elements turn around the disc's center.
_GOLDEN_ANGLE = math.pi * (3.0 - math.sqrt(5.0))


@dataclass(frozen=True)
class FeatureResponse:
    """The share of each pixel's optical depth that one albedo, phase law, and inclination supply.

    Parameters:
        feature: A feature that has the albedo and the phase law.
        inclination: The sine of the least elevation of the plane in which the features are drawn.
            The planet's light reaches them at that elevation and above.
        pixels: The flat grid indices, ascending and distinct, of the pixels where the law
            supplies any optical depth.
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
    camera: tuple[float, float, float] | None = None,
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
        camera: The camera's position in the ring frame, in the unit of ``r``, for a
            perspective view.  Each ring point then has its own direction to the observer.
            None for an orthographic view, where every point has the direction of ``frame``.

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
        (float(declared_value(response.feature, 'albedo')) / 4.0, response)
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
        # The surface point sends its light back along the element's direction, toward the
        # ring point: that gives its emission cosine and its phase.
        emission = -(hit_x * dir_x + hit_y * dir_y + hit_z * dir_z) / radius
        surface_phase = np.arccos(
            np.clip(-(dir_x * sun.x + dir_y * sun.y + dir_z * sun.z), -1.0, 1.0)
        )
        surface = planet.surface.reflectance(incidence, emission, surface_phase)
        # Each element lights the rings like a Sun of the strength I/F * dOmega / pi.
        strength = 2.0 * (1.0 - cos_edge)[:, np.newaxis] / N_ELEMENTS * surface
        # A point that no lit element reaches has no planet light, and the rest of its work
        # is the zero it would give.
        lit_rows = np.flatnonzero(np.any(strength > 0.0, axis=1))
        if lit_rows.size == 0:
            continue
        if lit_rows.size < chosen.size:
            chosen, radii = chosen[lit_rows], radii[lit_rows]
            cos_lam, sin_lam = cos_lam[lit_rows], sin_lam[lit_rows]
            dir_x, dir_y, dir_z = dir_x[lit_rows], dir_y[lit_rows], dir_z[lit_rows]
            strength = strength[lit_rows]
        if camera is None:
            toward = observer
        else:
            # The direction from this ring point to the camera.
            offset = (
                camera[0] - radii * cos_lam,
                camera[1] - radii * sin_lam,
                np.full(radii.shape, camera[2]),
            )
            span = np.sqrt(offset[0] ** 2 + offset[1] ** 2 + offset[2] ** 2)[:, np.newaxis]
            toward = tuple(component[:, np.newaxis] / span for component in offset)
        # The angle from the cross product keeps its precision near 0 and pi, where the
        # sharp phase laws peak.
        angle = np.arctan2(
            np.sqrt(
                (dir_y * toward[2] - dir_z * toward[1]) ** 2
                + (dir_z * toward[0] - dir_x * toward[2]) ** 2
                + (dir_x * toward[1] - dir_y * toward[0]) ** 2
            ),
            dir_x * toward[0] + dir_y * toward[1] + dir_z * toward[2],
        )
        # The ring's response at each element: the albedo and phase of the features at this
        # pixel, weighted by their shares of it.  Features of one inclination share a plane,
        # so each inclination sums its own response.
        phases: dict[float, NDArrayFloatType] = {}
        for albedo_over_4, response in laws:
            phase = phases.setdefault(response.inclination, np.zeros_like(angle))
            share = _share_at(response, chosen)
            # The law contributes zero where its share is 0, so it is evaluated only elsewhere.
            supplied = np.flatnonzero(share)
            if supplied.size:
                phase[supplied] += (
                    albedo_over_4
                    * share[supplied, np.newaxis]
                    * feature_phase(response.feature, angle[supplied])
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
