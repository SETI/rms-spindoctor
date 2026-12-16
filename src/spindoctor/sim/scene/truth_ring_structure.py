"""The clumps and kinks of a ring feature's structure, listed or drawn from a population.

A clump is a Gaussian gain in a feature's optical depth at one longitude, and a kink is a
Gaussian radial displacement of its edges.  A feature lists them one by one
(:class:`RingFeatureClump`, :class:`RingFeatureKink`) or asks for a population of them
(:class:`RingFeatureClumpPopulation`, :class:`RingFeatureKinkPopulation`).  A population
gives a count and a range for each value, and :func:`draw_clumps` and :func:`draw_kinks`
turn it into listed entries from a random stream.  The navigator never sees either form.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Annotated

import numpy as np
from pydantic import AfterValidator

from spindoctor.schema import SCHEMA_CONFIG, Float, Positive, PositiveInt, RuleError
from spindoctor.sim.scene.declare import EditorHint, FloatWithin, optional, required
from spindoctor.sim.scene.idealized_ring_orbit import RadialUnit
from spindoctor.sim.shared.ring import longitude_sigma

__all__ = [
    'ClumpGain',
    'RingFeatureClump',
    'RingFeatureClumpPopulation',
    'RingFeatureKink',
    'RingFeatureKinkPopulation',
    'draw_clumps',
    'draw_kinks',
]

#: A clump's gain in optical depth: at least -1, so a lone clump never makes the depth negative.
ClumpGain = Annotated[Float, AfterValidator(FloatWithin(-1.0, 1.0e4))]


@dataclass(frozen=True, kw_only=True)
class RingFeatureClump:
    """A clump: a Gaussian bump in a feature's optical depth at one longitude.

    Parameters:
        lam_deg: The longitude of the clump's center, in degrees.
        fwhm_deg: The clump's full width at half maximum in longitude, in degrees.
        tau_gain: The fractional gain in optical depth at the clump's center.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    lam_deg: Float = required(
        'truth',
        "The longitude of the clump's center, in degrees from the ascending node.",
    )
    fwhm_deg: Positive = required(
        'truth',
        "The clump's full width at half maximum in longitude, in degrees.",
    )
    tau_gain: ClumpGain = required(
        'truth',
        "The fractional gain in the feature's optical depth at the clump's center: the "
        "depth is multiplied by one plus the gain times the clump's Gaussian. A gain of -1 "
        'empties the center, and the clumps of a feature add before the multiplication.',
        editor=EditorHint(minimum=-1.0, maximum=1.0e4, decimals=3),
    )


@dataclass(frozen=True, kw_only=True)
class RingFeatureKink:
    """A kink: a Gaussian radial displacement of a feature's edges at one longitude.

    Parameters:
        lam_deg: The longitude of the kink's center, in degrees.
        fwhm_deg: The kink's full width at half maximum in longitude, in degrees.
        amp_px: The radial displacement at the center, in ring-plane pixels.
        amp_km: The radial displacement at the center, in km.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    lam_deg: Float = required(
        'truth',
        "The longitude of the kink's center, in degrees from the ascending node.",
    )
    fwhm_deg: Positive = required(
        'truth',
        "The kink's full width at half maximum in longitude, in degrees.",
    )
    amp_px: Float | None = optional(
        'truth',
        "The radial displacement at the kink's center, in ring-plane pixels; positive moves "
        'the edge outward. A band moves both edges together. Leave it out when ``amp_km`` '
        'is set.',
        default=0.0,
        editor=EditorHint(minimum=-1.0e4, maximum=1.0e4, decimals=2),
    )
    amp_km: Float | None = optional(
        'truth',
        "The radial displacement at the kink's center, in km, used in place of ``amp_px`` when "
        "the orbit's semimajor axis is in km.",
        when_absent='``amp_px`` gives the displacement',
        editor=EditorHint(minimum=-1.0e4, maximum=1.0e4, decimals=2),
    )


def _check_range(low: float, high: float, key: str) -> None:
    """Refuse a range whose low bound exceeds its high bound.

    Parameters:
        low: The range's first value.
        high: The range's second value.
        key: The key that holds the range.

    Raises:
        RuleError: If ``low`` exceeds ``high``.
    """
    if low > high:
        raise RuleError(
            f'gives the range [{low!r}, {high!r}] with its low bound above its high bound; '
            'write the smaller value first',
            at=(key,),
            reads=(key,),
        )


def _check_widths(fwhm_deg: tuple[float, float]) -> None:
    """Refuse a width range whose low bound is too small for a Gaussian standard deviation.

    Parameters:
        fwhm_deg: The range of widths, in degrees.

    Raises:
        RuleError: If the range is reversed or its low bound underflows to a zero
            standard deviation.
    """
    _check_range(fwhm_deg[0], fwhm_deg[1], 'fwhm_deg')
    if longitude_sigma(fwhm_deg[0]) <= 0.0:
        raise RuleError(
            f'sets a low width of {fwhm_deg[0]!r} degrees, so small that its Gaussian '
            'standard deviation in radians underflows to zero; the width must be large '
            'enough to give a positive standard deviation',
            at=('fwhm_deg',),
            reads=('fwhm_deg',),
        )


def _lon_range_span(lon_range_deg: tuple[float, float] | None) -> tuple[float, float]:
    """The first longitude and the prograde length of a population's longitude range.

    A range whose ends differ by exactly 360 degrees, such as ``[0, 360]``, is the whole
    ring.  Any other range reduces each end modulo 360 and runs prograde from the first to
    the second, as an arc does.

    Parameters:
        lon_range_deg: The range's two ends, in degrees, or None for the whole ring.

    Returns:
        The first longitude in degrees, reduced modulo 360, and the length in degrees, from
        above 0 to 360.

    Raises:
        RuleError: If the ends coincide modulo 360 without differing by 360, so the range
            is empty, or if the reduced ends are a full turn apart without differing by 360.
    """
    if lon_range_deg is None:
        return 0.0, 360.0
    start, end = float(lon_range_deg[0]), float(lon_range_deg[1])
    if end - start == 360.0:
        return start % 360.0, 360.0
    span = end % 360.0 - start % 360.0
    span = span + 360.0 if span < 0.0 else span
    if not 0.0 < span < 360.0:
        raise RuleError(
            f'gives a range of {span:g} degrees, after reducing each end modulo 360; give two '
            'different ends, or [0, 360] for the whole ring',
            at=('lon_range_deg',),
            reads=('lon_range_deg',),
        )
    return start % 360.0, span


@dataclass(frozen=True, kw_only=True)
class RingFeatureClumpPopulation:
    """A population of clumps drawn from ranges, added to a feature's listed clumps.

    Parameters:
        count: The number of clumps to draw.
        fwhm_deg: The range of the clumps' widths, in degrees.
        tau_gain: The range of the clumps' gains.
        lon_range_deg: The range of longitudes the clumps fall in, in degrees.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    count: PositiveInt = required('truth', 'The number of clumps to draw.')
    fwhm_deg: tuple[Positive, Positive] = required(
        'truth',
        "The range of the clumps' full widths at half maximum in longitude, in degrees. Each "
        'width is uniform between the two values, the smaller first.',
        label='Width range (deg)',
    )
    tau_gain: tuple[ClumpGain, ClumpGain] = required(
        'truth',
        "The range of the clumps' fractional gains in optical depth, each at least -1. Each "
        'gain is uniform between the two values, the smaller first.',
        label='Gain range',
    )
    lon_range_deg: tuple[Float, Float] | None = optional(
        'truth',
        'The longitudes the clump centers fall in, uniform between the two values, in degrees '
        'from the ascending node. The range runs prograde from the first value to the second '
        'and may pass 360. The range [0, 360] is the whole ring.',
        when_absent='the whole ring',
        label='Longitude range (deg)',
    )

    def __post_init__(self) -> None:
        """Refuse a reversed range, a width range that underflows, and an empty longitude range.

        Raises:
            RuleError: If a range has its low bound above its high bound, the low width
                underflows to a zero standard deviation, or the longitude range is empty.
        """
        _check_widths(self.fwhm_deg)
        _check_range(self.tau_gain[0], self.tau_gain[1], 'tau_gain')
        _lon_range_span(self.lon_range_deg)


@dataclass(frozen=True, kw_only=True)
class RingFeatureKinkPopulation:
    """A population of kinks drawn from ranges, added to a feature's listed kinks.

    Parameters:
        count: The number of kinks to draw.
        fwhm_deg: The range of the kinks' widths, in degrees.
        amp_px: The range of the kinks' displacements, in ring-plane pixels.
        amp_km: The range of the kinks' displacements, in km.
        lon_range_deg: The range of longitudes the kinks fall in, in degrees.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    count: PositiveInt = required('truth', 'The number of kinks to draw.')
    fwhm_deg: tuple[Positive, Positive] = required(
        'truth',
        "The range of the kinks' full widths at half maximum in longitude, in degrees. Each "
        'width is uniform between the two values, the smaller first.',
        label='Width range (deg)',
    )
    amp_px: tuple[Float, Float] | None = optional(
        'truth',
        "The range of the kinks' radial displacements, in ring-plane pixels. Each "
        'displacement is uniform between the two values, the smaller first. Set it when the '
        "orbit's semimajor axis is in pixels, and leave it out when ``amp_km`` is set.",
        when_absent='``amp_km`` gives the range',
        label='Displacement range (px)',
    )
    amp_km: tuple[Float, Float] | None = optional(
        'truth',
        "The range of the kinks' radial displacements, in km, used in place of ``amp_px`` when "
        "the orbit's semimajor axis is in km.",
        when_absent='``amp_px`` gives the range',
        label='Displacement range (km)',
    )
    lon_range_deg: tuple[Float, Float] | None = optional(
        'truth',
        'The longitudes the kink centers fall in, uniform between the two values, in degrees '
        'from the ascending node. The range runs prograde from the first value to the second '
        'and may pass 360. The range [0, 360] is the whole ring.',
        when_absent='the whole ring',
        label='Longitude range (deg)',
    )

    def __post_init__(self) -> None:
        """Refuse a reversed range, a missing or doubled amplitude range, and an empty one.

        Raises:
            RuleError: If a range has its low bound above its high bound, the low width
                underflows to a zero standard deviation, the longitude range is empty, the
                amplitude range is too wide to draw from, or not exactly one of ``amp_px``
                and ``amp_km`` is set.
        """
        _check_widths(self.fwhm_deg)
        if (self.amp_px is None) == (self.amp_km is None):
            raise RuleError(
                'needs exactly one of amp_px and amp_km, the one in the unit of '
                "the orbit's semimajor axis",
                at=('amp_px',),
                reads=('amp_px', 'amp_km'),
            )
        amp = self.amp_px if self.amp_km is None else self.amp_km
        assert amp is not None
        amp_key = 'amp_px' if self.amp_km is None else 'amp_km'
        _check_range(amp[0], amp[1], amp_key)
        if not math.isfinite(amp[1] - amp[0]):
            raise RuleError(
                f'gives the range [{amp[0]!r}, {amp[1]!r}], whose width is too large to draw '
                'from; give a narrower range',
                at=(amp_key,),
                reads=(amp_key,),
            )
        _lon_range_span(self.lon_range_deg)


def draw_clumps(
    population: RingFeatureClumpPopulation, rng: np.random.Generator
) -> tuple[RingFeatureClump, ...]:
    """Draw a population's clumps, each from its longitude, then its width, then its gain.

    Parameters:
        population: The population to draw.
        rng: The random stream of the feature's clumps.

    Returns:
        The drawn clumps, in the order drawn.
    """
    start, span = _lon_range_span(population.lon_range_deg)
    clumps = []
    for _ in range(int(population.count)):
        lam = (start + span * float(rng.random())) % 360.0
        fwhm = float(rng.uniform(*population.fwhm_deg))
        gain = float(rng.uniform(*population.tau_gain))
        clumps.append(RingFeatureClump(lam_deg=lam, fwhm_deg=fwhm, tau_gain=gain))
    return tuple(clumps)


def draw_kinks(
    population: RingFeatureKinkPopulation, rng: np.random.Generator, *, unit: RadialUnit
) -> tuple[RingFeatureKink, ...]:
    """Draw a population's kinks, each from its longitude, then its width, then its amplitude.

    Parameters:
        population: The population to draw.
        rng: The random stream of the feature's kinks.
        unit: The unit of the feature's orbit, which the drawn amplitudes are in.

    Returns:
        The drawn kinks, in the order drawn.
    """
    start, span = _lon_range_span(population.lon_range_deg)
    amp_range = population.amp_px if unit == 'px' else population.amp_km
    if amp_range is None:
        other = 'amp_km' if unit == 'px' else 'amp_px'
        raise RuleError(
            f'is in {other[4:]}, and the orbit gives its semimajor axis in {unit}; set '
            f'amp_{unit} instead',
            at=(other,),
            reads=(other,),
        )
    kinks = []
    for _ in range(int(population.count)):
        lam = (start + span * float(rng.random())) % 360.0
        fwhm = float(rng.uniform(*population.fwhm_deg))
        amp = float(rng.uniform(*amp_range))
        kinks.append(
            RingFeatureKink(
                lam_deg=lam,
                fwhm_deg=fwhm,
                amp_px=amp if unit == 'px' else None,
                amp_km=amp if unit == 'km' else None,
            )
        )
    return tuple(kinks)
