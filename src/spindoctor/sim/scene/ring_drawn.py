"""A ring feature's drawn orbit, and the checks on its drawn radius.

A feature's catalog orbit is known to the navigator.  The frame draws that orbit with the
feature's planted orbit error and kinks applied.  This module builds the drawn orbit,
samples its radius around the ring through the renderer's own radius function, and checks
that the radius stays positive at the scene's time.  The scene runs the check because the
time and the ring system's scale belong to the scene, and a feature alone holds only its own keys.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from spindoctor.schema import RuleError
from spindoctor.sim.scene.declare import declared_value
from spindoctor.sim.scene.fields import value_or
from spindoctor.sim.scene.idealized_ring_orbit import RadialUnit
from spindoctor.sim.scene.truth_ring import (
    RingFeatureEntry,
    RingFeatureOrbitError,
    RingSystem,
)
from spindoctor.sim.shared.ring import (
    RingKink,
    RingOrbit,
    compute_orbit_radii,
    longitude_sigma,
    ring_length_px,
    ring_orbit,
)
from spindoctor.support.types import NDArrayFloatType

__all__ = [
    'check_drawn_orbits',
    'drawn_orbit',
    'drawn_orbit_radii',
    'max_drawn_radius',
]

# Samples per kink, on each side of its center, in units of its sigma, and the spacing
# of those samples in sigmas.  A quarter of a sigma resolves the Gaussian's peak.
_WINDOW_SIGMAS = 8.0
_SPACING_SIGMAS = 0.25
# The whole-ring grid: whole degrees, or a quarter of the edge wave's period when that is
# finer, but never more than this many samples.
_MAX_RING_SAMPLES = 200_000


def _orbit_with_error(
    orbit: RingOrbit, error: RingFeatureOrbitError | None, *, unit: RadialUnit, km_per_pixel: float
) -> RingOrbit:
    """The catalog orbit with the planted per-feature ephemeris error applied.

    ``orbit_error`` is a truth key.  The render side displaces the drawn feature by these
    deltas, and the navigator predicts from the unmodified catalog orbit.  Features are
    therefore misplaced relative to the model (and to each other), as real ring features
    are by ephemeris error.  The drawn eccentric amplitude is clamped at zero, so the
    catalog ``ae`` clamps at a circular edge (a negative radial amplitude is not
    physical).  The error is in the catalog orbit's unit, and an error in km is turned
    into ring-plane pixels by the ring system's scale.

    Parameters:
        orbit: The parsed catalog orbit, in ring-plane pixels.
        error: The feature's planted orbit error, or None.
        unit: The unit of the catalog orbit; the error is in the same unit.
        km_per_pixel: The ring system's scale, in km per ring-plane pixel.

    Returns:
        The orbit actually rendered.
    """
    if error is None:
        return orbit
    delta_a, delta_ae = error.deltas(unit)
    if unit == 'km':
        delta_a /= km_per_pixel
        delta_ae /= km_per_pixel
    return replace(
        orbit,
        a=orbit.a + delta_a,
        ae=max(0.0, orbit.ae + delta_ae),
        long_peri=orbit.long_peri + float(declared_value(error, 'delta_long_peri_deg')),
    )


def drawn_orbit(catalog: RingOrbit, feature: RingFeatureEntry, *, km_per_pixel: float) -> RingOrbit:
    """The catalog orbit with the feature's planted orbit error and kinks applied.

    Both are truth keys, drawn here and left out of the navigator's prediction.  A band's
    outer orbit is drawn through this same function, so the kinks displace the band's
    other edge by the same amounts.

    Parameters:
        catalog: The parsed catalog orbit, in ring-plane pixels.
        feature: The scene's feature.
        km_per_pixel: The ring system's scale, in km per ring-plane pixel.

    Returns:
        The orbit actually rendered, in ring-plane pixels.
    """
    orbit = _orbit_with_error(
        catalog, feature.orbit_error, unit=feature.orbit.unit, km_per_pixel=km_per_pixel
    )
    structure = feature.structure
    if structure is None or not structure.kinks:
        return orbit
    kinks = tuple(
        RingKink(
            lam=math.radians(float(kink.lam_deg) % 360.0),
            sigma=longitude_sigma(kink.fwhm_deg),
            amp=float(
                value_or(ring_length_px(kink.amp_px, kink.amp_km, km_per_pixel=km_per_pixel), 0.0)
            ),
        )
        for kink in structure.kinks
    )
    return replace(orbit, kinks=kinks)


def _sample_longitudes(orbit: RingOrbit) -> NDArrayFloatType:
    """The longitudes, in radians, at which an orbit's drawn radius is sampled.

    The samples are a whole-ring grid, each kink's center, and a window around each kink
    whose spacing is a quarter of that kink's sigma, so two narrow kinks that overlap
    between whole degrees are both resolved.  The whole-ring grid is finer than whole
    degrees when the edge wave's period is shorter than four of them.

    Parameters:
        orbit: The drawn orbit.

    Returns:
        The longitudes, in radians.
    """
    count = 360
    wave = orbit.edge_wave
    if wave is not None and wave.wavelength > 0.0 and orbit.a > 0.0:
        period = wave.wavelength / orbit.a
        wanted = _MAX_RING_SAMPLES
        if period * _MAX_RING_SAMPLES >= 8.0 * math.pi:
            wanted = math.ceil(8.0 * math.pi / period)
        count = max(count, wanted)
    parts: list[NDArrayFloatType] = [np.linspace(0.0, 2.0 * math.pi, count, endpoint=False)]
    for kink in orbit.kinks:
        steps = math.ceil(_WINDOW_SIGMAS / _SPACING_SIGMAS)
        parts.append(kink.lam + kink.sigma * _SPACING_SIGMAS * np.arange(-steps, steps + 1))
    return np.concatenate(parts)


def drawn_orbit_radii(orbit: RingOrbit, *, epoch: float, time: float) -> NDArrayFloatType:
    """The drawn radii of an orbit around the ring, through the renderer's radius function.

    The radius includes the base orbit with its planted error, the radial modes, the edge
    wave, and the kinks, at the scene's time.

    Parameters:
        orbit: The drawn orbit, from :func:`drawn_orbit`.
        epoch: The ring epoch, in TDB seconds.
        time: The scene time, in TDB seconds.

    Returns:
        The radii at the sampled longitudes, in the orbit's radial units.
    """
    lam = _sample_longitudes(orbit)
    return np.asarray(compute_orbit_radii(lam, orbit, epoch=epoch, time=time), dtype=np.float64)


def max_drawn_radius(orbit: RingOrbit, *, epoch: float, time: float) -> float:
    """The largest radius an orbit is drawn at, over longitude.

    Parameters:
        orbit: The drawn orbit, from :func:`drawn_orbit`.
        epoch: The ring epoch, in TDB seconds.
        time: The scene time, in TDB seconds.

    Returns:
        The largest sampled radius, in the orbit's radial units.
    """
    return float(np.max(drawn_orbit_radii(orbit, epoch=epoch, time=time)))


def check_drawn_orbits(
    drawn: RingSystem, *, listed: RingSystem, km_per_pixel: float, epoch: float, time: float
) -> None:
    """Refuse kinks that move a feature's drawn orbit to a radius of zero or less.

    A feature with kinks is checked.  The check draws the feature's own orbit, the innermost
    edge of any kind, with its planted error, radial modes, edge wave, and kinks, at the
    scene's time.  It samples the radius around the whole ring, and in a window around each
    kink.  A band's explicit outer orbit is drawn and sampled the same way.  The check runs
    in the scene, because the scene holds the time and the frame's scale, and a feature
    alone holds only its own keys.

    Parameters:
        drawn: The ring system with its populations drawn into entries.
        listed: The scene's ring system before the draw, which tells whether a feature's kinks
            came from a population.
        km_per_pixel: The ring system's scale, in km per ring-plane pixel.
        epoch: The ring epoch, in TDB seconds.
        time: The scene time, in TDB seconds.

    Raises:
        RuleError: If a drawn orbit reaches a radius of zero or less at a sampled
            longitude.  The key path is relative to the ring system.
    """
    listed_features = listed.features or ()
    for index, feature in enumerate(drawn.features or ()):
        structure = feature.structure
        if structure is None or not structure.kinks:
            continue
        catalogs = [feature.orbit]
        outer = getattr(feature, 'outer_orbit', None)
        if outer is not None:
            catalogs.append(outer)
        worst_radius = math.inf
        worst_lam = 0.0
        unit = feature.orbit.unit
        for catalog in catalogs:
            orbit = drawn_orbit(
                ring_orbit(catalog, km_per_pixel=km_per_pixel), feature, km_per_pixel=km_per_pixel
            )
            lam = _sample_longitudes(orbit)
            with np.errstate(all='ignore'):
                radii = np.asarray(compute_orbit_radii(lam, orbit, epoch=epoch, time=time))
            bad = np.flatnonzero(~np.isfinite(radii))
            if bad.size:
                raise RuleError(
                    f'gives a drawn orbit whose radius is not a finite number at longitude '
                    f'{math.degrees(float(lam[bad[0]])) % 360.0:.4g} degrees at the scene time; '
                    'widen the narrowest kink or lengthen the edge wave so the radius can be '
                    'evaluated',
                    at=('features', index, 'structure', 'kinks'),
                    reads=(
                        ('features', index, 'orbit'),
                        ('features', index, 'structure'),
                    ),
                )
            worst = int(np.argmin(radii))
            if float(radii[worst]) < worst_radius:
                worst_radius = float(radii[worst])
                worst_lam = float(lam[worst])
                unit = catalog.unit
        if worst_radius > 0.0:
            continue
        scale = km_per_pixel if unit == 'km' else 1.0
        listed_structure = listed_features[index].structure
        from_population = listed_structure is not None and (
            listed_structure.kink_population is not None
        )
        from_list = listed_structure is not None and bool(listed_structure.kinks)
        sources = [
            key
            for key, used in (('kinks', from_list), ('kink_population', from_population))
            if used
        ] or ['kinks']
        hint = (
            '; the kinks include those drawn from kink_population, so narrow its amplitude '
            'range or lower its count'
            if from_population
            else ''
        )
        longitude = math.degrees(worst_lam) % 360.0
        raise RuleError(
            f'moves the orbit to a radius of {worst_radius * scale:.3g} {unit} at '
            f'longitude {longitude:.4g} degrees at the scene time; the kinks, the modes, and '
            f'the edge wave must leave the drawn orbit, and the band outside it, at a '
            f'positive radius{hint}',
            at=('features', index, 'structure', sources[0]),
            reads=(
                ('features', index, 'orbit', f'a_{unit}'),
                *(('features', index, 'structure', key) for key in sources),
            ),
        )
