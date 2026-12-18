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

**The features' shares.**  :func:`~spindoctor.sim.render.rings.render.render_plane` weighs, for
each albedo and phase law, the pixels that the plane's features cover.  A gap takes its optical
depth once, from all the material in the part of a pixel's footprint that it overlaps, so the
shares are reduced by what the gaps leave.  :func:`covered_part` finds the part of a footprint
that a feature covers, :func:`left_by_gaps` the share of it that the gaps leave, and
:func:`response_shares` the responses that the planet's light is computed from.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from spindoctor.sim.render.rings.footprint import DepthShare
from spindoctor.sim.render.rings.photometry import feature_phase, ring_scattering_factor
from spindoctor.sim.render.rings.profiles import FeatureBoundaries
from spindoctor.sim.render.rings.shadows import RingFrame, RingPlanet, RingSun
from spindoctor.sim.scene.declare import declared_value
from spindoctor.sim.scene.truth_ring import RingFeatureEntry
from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType, NDArrayIntType

__all__ = [
    'N_ELEMENTS',
    'FeatureResponse',
    'GapSpan',
    'Reach',
    'ResponseParts',
    'covered_part',
    'left_by_gaps',
    'planetshine_intensity',
    'response_shares',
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


# The number of array elements that one block of the gaps' shares works through at once: the
# entries of the block times the cuts of each entry times the entries that it is compared with.
_PIECE_WORK = 20_000_000


# A share of a weight below this is the rounding of a gap that takes the whole of it.
_ROUNDING = 1.0e-12


@dataclass(frozen=True)
class GapSpan:
    """Where a gap lies at the pixels of a strip of the grid that it can reach.

    Parameters:
        pixels: The flat grid indices of the pixels, in increasing order.
        inner: The gap's inner radius at each pixel's longitude.
        outer: The gap's outer radius at each pixel's longitude.
        tau: The gap's optical depth at each pixel's longitude.
        lam: The ring-plane longitude of each pixel's center, in radians.
    """

    pixels: NDArrayIntType
    inner: NDArrayFloatType
    outer: NDArrayFloatType
    tau: NDArrayFloatType
    lam: NDArrayFloatType


@dataclass(frozen=True)
class Reach:
    """The part of a pixel's footprint that a feature covers though it misses the center.

    Parameters:
        start: The smallest radius of the covered part.
        stop: The largest radius of the covered part.
        footprint: The radial length of the whole footprint.
    """

    start: NDArrayFloatType
    stop: NDArrayFloatType
    footprint: NDArrayFloatType


@dataclass
class ResponseParts:
    """The pixels that the features of one albedo, phase law, and inclination weigh or lie beside.

    Parameters:
        feature: A feature that has the albedo and the phase law.
        inclination: The sine of the least elevation of the features' own plane.
        pixels: The flat grid indices of each batch of pixels.
        weights: The tau weight of the features at each batch's pixels.  A pixel whose center
            lies outside a feature but whose footprint reaches its boundary takes the weight
            that the feature has over the covered part of the footprint.
        lit_weights: The weights of each batch scaled by the features' brightness.
        held: For each batch, which pixels have the feature's own material at their center.
            The material that a gap takes from the pixel's center takes the same share of
            those weights.
        reach_weights: For each batch, the weight that the feature has over the part of the
            footprint that it covers.
        reach: For each batch, the part of the footprint that the feature covers.
    """

    feature: RingFeatureEntry
    inclination: float
    pixels: list[NDArrayIntType] = field(default_factory=list)
    weights: list[NDArrayFloatType] = field(default_factory=list)
    lit_weights: list[NDArrayFloatType] = field(default_factory=list)
    held: list[NDArrayBoolType] = field(default_factory=list)
    reach_weights: list[NDArrayFloatType] = field(default_factory=list)
    reach: list[Reach] = field(default_factory=list)


def covered_part(
    contribution: NDArrayFloatType,
    r: NDArrayFloatType,
    half: NDArrayFloatType,
    bounds: FeatureBoundaries,
    breakpoints: list[NDArrayFloatType],
) -> tuple[NDArrayFloatType, NDArrayFloatType]:
    """The radii between which a feature covers a pixel's footprint.

    A band covers the footprint between its two boundaries.  A feature with one boundary
    covers the footprint on the side of the boundary that holds the pixel's center, or on the
    other side where the center is outside the feature, as far as the footprint reaches.

    Parameters:
        contribution: The feature's optical depth at each pixel's center.
        r: The radius of each pixel's center.
        half: Half the radial length of each pixel's footprint.
        bounds: The feature's orbit radii at each pixel's longitude.
        breakpoints: The radii where the feature's optical depth steps or bends.

    Returns:
        The smallest and largest radius of the covered part, which are equal where the
        feature covers none of it.
    """
    if bounds.outer is not None:
        start = np.maximum(bounds.inner, r - half)
        stop = np.minimum(bounds.outer, r + half)
        return start, np.maximum(stop, start)
    start = np.zeros(r.shape)
    stop = np.zeros(r.shape)
    best = np.zeros(r.shape)
    held = contribution > 0.0
    for r_break in breakpoints:
        above = r_break > r
        low = np.where(
            above,
            np.where(held, r - half, r_break),
            np.where(held, np.maximum(r_break, r - half), r - half),
        )
        high = np.where(
            above,
            np.where(held, np.minimum(r_break, r + half), r + half),
            np.where(held, r + half, r_break),
        )
        share = np.clip(high - low, 0.0, None)
        nearer = share > best
        start = np.where(nearer, low, start)
        stop = np.where(nearer, high, stop)
        best = np.maximum(best, share)
    return start, stop


def left_by_gaps(
    pixels: NDArrayIntType,
    start: NDArrayFloatType,
    stop: NDArrayFloatType,
    weight: NDArrayFloatType,
    footprint: NDArrayFloatType,
    gaps: list[GapSpan],
    *,
    share: Callable[..., NDArrayFloatType] | None = None,
) -> NDArrayFloatType:
    """The share of each feature's covered part that the gaps leave.

    Each entry is one feature's covered part of one pixel's footprint.  The covered parts of a
    pixel's entries and the gaps divide the radii into pieces, in each of which the material
    and the gaps' depth are constant.  A gap takes its depth once from the material over a
    piece, and the entries share what it takes in proportion to their own material there.
    When the entries are one plane of several, the plane gives up its share of the gap's depth
    over each piece, and the boundaries that step the share cut the pieces too.  Only a pixel
    that a gap overlaps is worked out.

    Parameters:
        pixels: The flat grid index of each entry's pixel.
        start: The smallest radius of each entry's covered part.
        stop: The largest radius of each entry's covered part.
        weight: The feature's tau weight over each entry's covered part.
        footprint: The radial length of each entry's whole footprint.
        gaps: Where each gap lies at the pixels that it can reach.
        share: The share of a gap's depth that the plane gives up at ring-plane radii and
            longitudes (see :func:`plane_depth_shares`), or None to give up all of it.

    Returns:
        The share of each entry's weight that is left, 1 where no gap overlaps the entry's
        pixel.
    """
    left = np.ones(pixels.shape)
    if not gaps or pixels.size == 0:
        return left

    def lookup(pick: NDArrayIntType, gap: GapSpan) -> tuple[NDArrayFloatType, ...]:
        """The gap's inner radius, outer radius, depth per unit of radius, and longitude."""
        where = np.minimum(np.searchsorted(gap.pixels, pixels[pick]), gap.pixels.size - 1)
        found = gap.pixels[where] == pixels[pick]
        return (
            gap.inner[where],
            gap.outer[where],
            np.where(found, gap.tau[where] / footprint[pick], 0.0),
            gap.lam[where],
        )

    # An entry that no gap overlaps keeps all its weight.  The material of the other entries of
    # its pixel matters only to an entry that a gap overlaps.
    reached = np.zeros(pixels.shape, dtype=np.bool_)
    longitude = np.zeros(pixels.shape)
    for gap in gaps:
        # Only an entry within the gap's whole radial extent can be overlapped.
        near = np.flatnonzero((stop > gap.inner.min()) & (start < gap.outer.max()) & ~reached)
        lower, upper, depth, lam = lookup(near, gap)
        hit = (depth > 0.0) & (np.minimum(stop[near], upper) > np.maximum(start[near], lower))
        reached[near] = hit
        longitude[near[hit]] = lam[hit]
    chosen = np.flatnonzero(reached)
    if chosen.size == 0:
        return left
    # The entries of each such pixel, padded to the same count, give the material at each entry.
    mates = np.flatnonzero(np.isin(pixels, pixels[chosen]))
    mates = mates[np.argsort(pixels[mates], kind='stable')]
    mate_pixels, group = np.unique(pixels[mates], return_inverse=True)
    column = np.arange(mates.size) - np.searchsorted(group, np.arange(mate_pixels.size))[group]
    low = np.zeros((mate_pixels.size, column.max() + 1))
    high = np.zeros(low.shape)
    density = np.zeros(low.shape)
    length = stop[mates] - start[mates]
    low[group, column] = start[mates]
    high[group, column] = stop[mates]
    density[group, column] = np.divide(
        weight[mates], length, out=np.zeros(mates.size), where=length > 0.0
    )
    # Work through the entries in blocks, to bound the arrays of pieces.  The largest arrays
    # hold a value for each entry, piece, and mate or gap.
    steps = 0
    if isinstance(share, DepthShare):
        steps = len(share.edge_radii(longitude[chosen[:1]]))
    pieces = 2 * low.shape[1] + 2 * len(gaps) + steps + 2
    size = max(1, _PIECE_WORK // (pieces * max(low.shape[1], len(gaps))))
    for block in np.array_split(chosen, max(1, -(-chosen.size // size))):
        found = [lookup(block, gap) for gap in gaps]
        inner = np.stack([f[0] for f in found], axis=1)
        outer = np.stack([f[1] for f in found], axis=1)
        depth = np.stack([f[2] for f in found], axis=1)
        own_low, own_high = start[block, None], stop[block, None]
        # Only the gaps that overlap an entry cut its covered part.
        takes = (depth > 0.0) & (np.minimum(own_high, outer) > np.maximum(own_low, inner))
        keep = np.argsort(~takes, axis=1, kind='stable')[:, : int(takes.sum(axis=1).max())]
        inner = np.take_along_axis(inner, keep, axis=1)
        outer = np.take_along_axis(outer, keep, axis=1)
        active = np.take_along_axis(takes, keep, axis=1)
        depth = np.where(active, np.take_along_axis(depth, keep, axis=1), 0.0)
        # A padded gap does not overlap any part of the entry, so its radii become the
        # entry's own lower end.
        inner = np.where(active, inner, own_low)
        outer = np.where(active, outer, own_low)
        mine = np.searchsorted(mate_pixels, pixels[block])
        stepped = [low[mine], high[mine], inner, outer, own_low, own_high]
        if isinstance(share, DepthShare):
            stepped.extend(radius[:, None] for radius in share.edge_radii(longitude[block]))
        cuts = np.concatenate(stepped, axis=1)
        cuts = np.sort(np.clip(cuts, own_low, own_high))
        middle = ((cuts[:, :-1] + cuts[:, 1:]) / 2.0)[:, :, None]
        material = np.sum(
            np.where((low[mine][:, None] <= middle) & (middle < high[mine][:, None]), 1.0, 0.0)
            * density[mine][:, None],
            axis=2,
        )
        taken = np.sum(
            np.where((inner[:, None] <= middle) & (middle < outer[:, None]), 1.0, 0.0)
            * depth[:, None],
            axis=2,
        )
        if share is not None:
            across = middle[:, :, 0]
            where_at = np.broadcast_to(longitude[block, None], across.shape)
            taken = taken * share(r=across, lam=where_at)
            if isinstance(share, DepthShare):
                # The plane's depth over the piece is what its share divides, and so what a
                # gap takes from.  A ramp's nominal depth is not.
                local = share.depth(r=across, lam=where_at) / footprint[block, None]
                material = np.where(material > 0.0, local, 0.0)
        kept = np.clip(1.0 - taken / np.where(material > 0.0, material, 1.0), 0.0, 1.0)
        covered = (own_high - own_low)[:, 0]
        left[block] = np.divide(
            np.sum(np.diff(cuts, axis=1) * kept, axis=1),
            covered,
            out=np.ones(block.size),
            where=covered > 0.0,
        )
    return left


def response_shares(
    parts: list[ResponseParts],
    surviving: NDArrayFloatType,
    gaps: list[GapSpan],
    *,
    depth_share: Callable[..., NDArrayFloatType] | None = None,
) -> list[FeatureResponse]:
    """Each part's share of a pixel's emission, for the planet's light.

    A part stores only the pixels that it weighs, so the storage follows the pixels that the
    features cover and not the grid, however many laws there are.

    Parameters:
        parts: For each distinct albedo and phase law, a feature that has it, the pixels
            that its features weigh, and their weights.
        surviving: At each pixel, the share of the material at its center that no gap takes
            away.  A weight that comes from material at the center is scaled by it.
        gaps: Where each gap lies at the pixels that it can reach.  A weight that comes from the
            footprint's reach is reduced by the share of the material over the part of the
            footprint that the feature covers, all features' together, that the gaps take.
        depth_share: The share of a gap's depth that the plane gives up at ring-plane radii and
            longitudes, or None to give up all of it.

    Returns:
        One response for each part.  A pixel's shares are the weights of the parts at the
        pixel over their sum.
    """
    merged: list[
        tuple[RingFeatureEntry, float, NDArrayIntType, NDArrayFloatType, NDArrayFloatType]
    ] = []
    parts = [part for part in parts if part.pixels]
    if not parts:
        return []
    # A gap takes its optical depth once, from all the material in the part of the footprint
    # that it overlaps, and not from each feature separately.
    every_left: NDArrayFloatType | None = None
    if gaps:
        every_left = left_by_gaps(
            np.concatenate([np.concatenate(part.pixels) for part in parts]),
            np.concatenate([r.start for part in parts for r in part.reach]),
            np.concatenate([r.stop for part in parts for r in part.reach]),
            np.concatenate([np.concatenate(part.reach_weights) for part in parts]),
            np.concatenate([r.footprint for part in parts for r in part.reach]),
            gaps,
            share=depth_share,
        )
    offset = 0
    total = np.zeros(surviving.size)
    # The dense accumulators of one part, cleared after each part.
    weights = np.zeros(surviving.size)
    lit = np.zeros(surviving.size)
    touched = np.zeros(surviving.size, dtype=np.bool_)
    for part in parts:
        # Each batch is one feature's pixels, each once, so a pixel takes the batches' weights
        # in the order of the batches.
        for batch, flat in enumerate(part.pixels):
            raw = part.weights[batch]
            left: NDArrayFloatType = np.ones(flat.size)
            if every_left is not None:
                left = every_left[offset : offset + flat.size]
                offset += flat.size
                left = np.where(left < _ROUNDING, 0.0, left)
            # A gap that takes the material at a pixel's center takes the same share of each
            # feature's weight there.  A gap that takes the part of the footprint beyond a
            # boundary takes its optical depth from the material over that part, which the
            # features share.
            # A pixel whose center a gap clears keeps what the gap leaves of the part of the
            # footprint that the feature covers.
            center = surviving.flat[flat]
            cleared = np.clip(
                part.reach_weights[batch] * left / np.where(raw > 0.0, raw, 1.0), 0.0, 1.0
            )
            cleared = np.where(cleared < _ROUNDING, 0.0, cleared)
            keep = np.where(part.held[batch], np.where(center < _ROUNDING, cleared, center), left)
            weights[flat] += raw * keep
            lit[flat] += part.lit_weights[batch] * keep
            touched[flat] = True
        # The part's entries are spent, and a frame-sized feature's are the largest arrays here.
        part.pixels.clear()
        part.weights.clear()
        part.lit_weights.clear()
        part.held.clear()
        part.reach_weights.clear()
        pixels = np.flatnonzero(touched)
        total[pixels] += weights[pixels]
        merged.append((part.feature, part.inclination, pixels, weights[pixels], lit[pixels]))
        weights.fill(0.0)
        lit.fill(0.0)
        touched.fill(False)
    if not merged:
        return []

    # The brightness of a feature scales its light and leaves the share of the pixel's optical
    # depth that it supplies, as it does in the light of the Sun.
    # A pixel whose every weight a gap has taken away has no share to give.
    def share(pixels: NDArrayIntType, lit: NDArrayFloatType) -> NDArrayFloatType:
        """A part's light over the pixels' total weight, 0 where the total is 0."""
        whole = total[pixels]
        return np.divide(lit, whole, out=np.zeros_like(lit), where=whole > 0.0)

    return [
        FeatureResponse(feature, inclination, pixels, share(pixels, lit))
        for feature, inclination, pixels, _weights, lit in merged
    ]
