"""A scene's ``ring_system`` block as the renderer reads it: :class:`RingSystem`.

:class:`RingSystem` extends
:class:`~spindoctor.sim.scene.idealized_ring.IdealizedRingSystem`
with the keys only the test knows: the azimuthal brightness structure and the embedded
moonlets, clutter that crosses the navigable edges and that no catalog holds.  Its
features are the truth members of a tagged union on the feature kind
(:data:`RingFeatureEntry`).  Each member extends the idealized member of its kind with
the keys of :class:`RingFeature`: the feature's single-scattering albedo, its
Henyey-Greenstein asymmetry, and the planted error in its orbit.  The navigator predicts
from the catalog orbit and a geometric template, so every truth key is a planted
difference between the frame and the prediction.

The constants here are the defaults the renderer reads too, so each is written once.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Annotated

import numpy as np

from spindoctor.schema import (
    SCHEMA_CONFIG,
    Bool,
    Float,
    NonNeg,
    Positive,
    PositiveInt,
    RuleError,
    tagged,
)
from spindoctor.sim.scene.declare import (
    Asymmetry,
    EditorHint,
    declared_value,
    optional,
    required,
)
from spindoctor.sim.scene.fields import ring_key_sentence
from spindoctor.sim.scene.idealized_ring import (
    IdealizedRingFeature,
    IdealizedRingFeatureEdge,
    IdealizedRingFeatureEnvelope,
    IdealizedRingFeatureGap,
    IdealizedRingFeatureRamp,
    IdealizedRingFeatureRinglet,
    IdealizedRingFeatureWave,
    IdealizedRingSystem,
)
from spindoctor.sim.scene.idealized_ring_orbit import RadialUnit, RingFeatureOrbit
from spindoctor.sim.scene.truth_ring_error import (
    RingFeatureOrbitErrorEdgeWave,
    RingFeatureOrbitErrorMode,
    RingFeatureShapeError,
    check_shape_error,
)
from spindoctor.sim.scene.truth_ring_structure import (
    RingFeatureClump,
    RingFeatureClumpPopulation,
    RingFeatureKink,
    RingFeatureKinkPopulation,
    draw_clumps,
    draw_kinks,
)
from spindoctor.sim.seeds import derive_effect_seed
from spindoctor.sim.shared.ring import compute_edge_radius_at_angle, longitude_sigma

__all__ = [
    'DEFAULT_MODULATION_M',
    'DEFAULT_MOONLET_RADIUS_PX',
    'DEFAULT_RING_ALBEDO',
    'DEFAULT_RING_PHASE_POWER_INDEX',
    'RingAzimuthal',
    'RingAzimuthalModulation',
    'RingAzimuthalSpokes',
    'RingFeature',
    'RingFeatureEdge',
    'RingFeatureEntry',
    'RingFeatureEnvelope',
    'RingFeatureGap',
    'RingFeatureOrbitError',
    'RingFeatureRamp',
    'RingFeatureRinglet',
    'RingFeatureShapeError',
    'RingFeatureStructure',
    'RingFeatureWave',
    'RingMoonlet',
    'RingMoonletPropeller',
    'RingSystem',
    'drawn_ring_system',
]

#: How far inside its inner orbit, as a fraction of the semimajor axis, a band's outer orbit
#: may dip before the band counts as crossed: two orbits that touch are not crossed.
_CROSSING_TOLERANCE = 1.0e-9

#: The single-scattering albedo (times its normalization) of a feature that leaves
#: ``albedo`` out; dusty features set higher values.
DEFAULT_RING_ALBEDO = 0.5
#: The index of the power-law phase function of a feature that leaves ``phase_g`` out: the
#: B ring's fit of Poulet et al. (2000, Icarus 145, 147-165), ``n = 1.8``.
DEFAULT_RING_PHASE_POWER_INDEX = 1.8
#: The azimuthal wavenumber of a brightness modulation that leaves ``m`` out.
DEFAULT_MODULATION_M = 1
#: The radius, in image pixels, of the disc of a moonlet that leaves ``radius_px`` out.
DEFAULT_MOONLET_RADIUS_PX = 1.0

_MODULATION = 'ring_system.azimuthal.modulation'
_SPOKES = 'ring_system.azimuthal.spokes'


@dataclass(frozen=True, kw_only=True)
class RingAzimuthalModulation:
    """A low-frequency brightness modulation in longitude, as self-gravity wakes make.

    Parameters:
        amplitude: The modulation's amplitude.
        m: The modulation's azimuthal wavenumber.
        brightness_peak_longitude_deg: The longitude of a brightness peak, in degrees.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    amplitude: NonNeg = required(
        'truth',
        'The fractional amplitude of the brightness modulation.',
    )
    m: PositiveInt | None = optional(
        'truth',
        "The modulation's azimuthal wavenumber: the number of brightness peaks around the ring.",
        default=DEFAULT_MODULATION_M,
        label='Wavenumber m',
    )
    brightness_peak_longitude_deg: Float | None = optional(
        'truth',
        ring_key_sentence(_MODULATION, 'brightness_peak_longitude_deg'),
        default=0.0,
    )


@dataclass(frozen=True, kw_only=True)
class RingAzimuthalSpokes:
    """A seeded field of spokes: wedges sharp in longitude and broad in radius.

    Parameters:
        count: The number of spokes.
        r_inner_px: The inner radius of the spoke band, in ring-plane pixels.
        r_outer_px: The outer radius of the spoke band, in ring-plane pixels.
        contrast: The spokes' fractional brightness change.
        width_deg: Each spoke's width in longitude, in degrees.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    count: PositiveInt = required(
        'truth',
        'The number of spokes, placed at seeded longitudes.',
    )
    r_inner_px: Positive = required(
        'truth',
        ring_key_sentence(_SPOKES, 'r_inner_px'),
        label='Inner radius (px)',
    )
    r_outer_px: Positive = required(
        'truth',
        ring_key_sentence(_SPOKES, 'r_outer_px', more='It exceeds ``r_inner_px``.'),
        label='Outer radius (px)',
    )
    contrast: Float = required(
        'truth',
        "The spokes' fractional brightness change; a negative contrast darkens.",
    )
    width_deg: Positive = required(
        'truth',
        "Each spoke's width in longitude, in degrees.",
    )

    def __post_init__(self) -> None:
        """Refuse a spoke band whose outer radius does not exceed its inner one.

        Raises:
            RuleError: If ``r_outer_px`` is not greater than ``r_inner_px``.
        """
        if self.r_outer_px <= self.r_inner_px:
            raise RuleError(
                f'must exceed r_inner_px; got {self.r_inner_px!r}..{self.r_outer_px!r}',
                at=('r_outer_px',),
                reads=('r_inner_px', 'r_outer_px'),
            )


@dataclass(frozen=True, kw_only=True)
class RingAzimuthal:
    """Brightness structure in longitude: it scales the light, not the optical depth.

    Parameters:
        modulation: A low-frequency brightness modulation.
        spokes: A seeded field of spokes.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    modulation: RingAzimuthalModulation | None = optional(
        'truth',
        'A low-frequency brightness modulation in longitude.',
        when_absent='no modulation',
    )
    spokes: RingAzimuthalSpokes | None = optional(
        'truth',
        'A seeded field of spokes between two radii.',
        when_absent='no spokes',
    )


@dataclass(frozen=True, kw_only=True)
class RingFeatureOrbitError:
    """The planted error in a feature's orbit, which the renderer applies alone.

    The navigator predicts from the catalog orbit and sees the misplacement only in the
    frame.  The extra modes add to the catalog's, and the edge wave replaces the catalog's,
    on every edge of a band.

    Parameters:
        delta_a_px: The error in the semimajor axis, in ring-plane pixels.
        delta_a_km: The error in the semimajor axis, in km.
        delta_ae_px: The error in ``ae_px``, in ring-plane pixels.
        delta_ae_km: The error in ``ae_km``, in km.
        delta_long_peri_deg: The error in the pericenter longitude, in degrees.
        extra_modes: Radial modes drawn in addition to the catalog's.
        edge_wave: The edge wave drawn in place of the catalog's.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    delta_a_px: Float | None = optional(
        'truth',
        'The error added to the semimajor axis as drawn, in ring-plane pixels. The drawn '
        'semimajor axis stays positive.',
        default=0.0,
        label='Delta a (px)',
    )
    delta_a_km: Float | None = optional(
        'truth',
        'The error added to ``a_km`` as drawn, in km, set in place of ``delta_a_px`` for an '
        'orbit in km. The drawn semimajor axis stays positive.',
        when_absent='``delta_a_px`` gives the error on a pixel orbit, and a km orbit takes 0',
        editor=EditorHint(minimum=-1.0e4, maximum=1.0e4, decimals=3),
        label='Delta a (km)',
    )
    delta_ae_px: Float | None = optional(
        'truth',
        'The error added to ``ae_px`` as drawn, in ring-plane pixels. A drawn value below '
        'zero is drawn as zero, a circular edge, and the drawn value stays below the drawn '
        'semimajor axis.',
        default=0.0,
        label='Delta ae (px)',
    )
    delta_ae_km: Float | None = optional(
        'truth',
        'The error added to ``ae_km`` as drawn, in km, set in place of ``delta_ae_px`` for '
        'an orbit in km, with the same limits.',
        when_absent='``delta_ae_px`` gives the error on a pixel orbit, and a km orbit takes 0',
        editor=EditorHint(minimum=-1.0e4, maximum=1.0e4, decimals=3),
        label='Delta ae (km)',
    )

    def deltas(self, unit: RadialUnit) -> tuple[float, float]:
        """The errors in the semimajor axis and the eccentric amplitude, in one unit.

        Parameters:
            unit: The unit of the orbit the error displaces.

        Returns:
            ``(delta_a, delta_ae)`` in ``unit``; an error left out is 0.
        """
        delta_a = getattr(self, f'delta_a_{unit}')
        delta_ae = getattr(self, f'delta_ae_{unit}')
        return (
            0.0 if delta_a is None else float(delta_a),
            0.0 if delta_ae is None else float(delta_ae),
        )

    delta_long_peri_deg: Float | None = optional(
        'truth',
        'The error added to the pericenter longitude as drawn, in degrees.',
        default=0.0,
        label='Delta pericenter longitude (deg)',
    )
    extra_modes: tuple[RingFeatureOrbitErrorMode, ...] | None = optional(
        'truth',
        "Radial modes drawn in addition to the orbit's own modes, each an m-lobed radial "
        "distortion of the edge, in the orbit's unit. A band's outer edge takes them as well. "
        "The amplitude is the innermost edge's, and the outer edge of a band built from a "
        'width takes the same amplitude.',
        when_absent='no extra modes',
    )
    edge_wave: RingFeatureOrbitErrorEdgeWave | None = optional(
        'truth',
        "An edge wave drawn in place of the orbit's own, in ring-plane pixels. A band's outer "
        "edge takes it as well. The amplitude is the innermost edge's, and the outer edge of "
        'a band built from a width takes the same amplitude, with the wavelength measured '
        'along its longer circumference.',
        when_absent="the drawn edge wave is the orbit's own",
    )


# The kinds that draw a single edge or a wave train launched from one.  They lack a radial
# band, so they refuse an arc and clumps.
_KINDS_WITHOUT_ARCS = ('edge', 'wave')


@dataclass(frozen=True, kw_only=True)
class RingFeatureStructure:
    """How a feature varies around the ring: drawn in the frame, absent from the catalog.

    An arc is the part of the ring a feature fills.  A clump is a Gaussian gain in its
    optical depth at one longitude.  Both scale the optical depth, so they show in the
    transmission as well as the brightness.  A kink displaces the feature's edges.  The
    azimuthal block scales the feature's brightness alone, as the ring system's own
    azimuthal block does for every feature.  The navigator never sees any of it.

    Parameters:
        lon_start_deg: The longitude where the arc begins, in degrees.
        lon_end_deg: The longitude where the arc ends, in degrees.
        lon_taper_deg: The length of the raised-cosine ramp at each end of the arc, in degrees.
        clumps: The feature's listed clumps.
        kinks: The feature's listed kinks.
        clump_population: Clumps drawn from ranges.
        kink_population: Kinks drawn from ranges.
        azimuthal: Brightness modulation and spokes that scale this feature alone.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    lon_start_deg: Float | None = optional(
        'truth',
        'The longitude where the arc begins, in degrees from the ascending node. The arc '
        'runs prograde from here to ``lon_end_deg`` and may pass 360. Set it together with '
        '``lon_end_deg``.',
        when_absent='the feature fills the whole ring',
        editor=EditorHint(minimum=-360.0, maximum=720.0, decimals=2),
    )
    lon_end_deg: Float | None = optional(
        'truth',
        'The longitude where the arc ends, in degrees. The arc spans more than 0 and fewer '
        'than 360 degrees. Set it together with ``lon_start_deg``.',
        when_absent='the feature fills the whole ring',
        editor=EditorHint(minimum=-360.0, maximum=720.0, decimals=2),
    )
    lon_taper_deg: NonNeg | None = optional(
        'truth',
        'The length of the raised-cosine ramp at each end of the arc, in degrees, rising from '
        'zero optical depth at the end to the full depth. Two tapers fit within the arc.',
        default=0.0,
        editor=EditorHint(minimum=0.0, maximum=180.0, decimals=2),
    )
    clumps: tuple[RingFeatureClump, ...] | None = optional(
        'truth',
        "Gaussian gains in the feature's optical depth, each at its own longitude.",
        when_absent='no clumps',
    )
    kinks: tuple[RingFeatureKink, ...] | None = optional(
        'truth',
        "Gaussian radial displacements of the feature's edges, each at its own longitude.",
        when_absent='no kinks',
    )
    clump_population: RingFeatureClumpPopulation | None = optional(
        'truth',
        "Clumps drawn from ranges, added after the feature's listed clumps. The draw is "
        "seeded by the scene's ``random_seed`` and the feature's position in the list, so "
        'one scene always draws the same clumps.',
        when_absent='the feature has only its listed clumps',
    )
    kink_population: RingFeatureKinkPopulation | None = optional(
        'truth',
        "Kinks drawn from ranges, added after the feature's listed kinks. The draw is "
        "seeded by the scene's ``random_seed`` and the feature's position in the list, so "
        'one scene always draws the same kinks.',
        when_absent='the feature has only its listed kinks',
    )
    azimuthal: RingAzimuthal | None = optional(
        'truth',
        "Brightness modulation and spokes that scale this feature's light alone, not its "
        'optical depth. The spoke radii are ring-plane pixels, as in the ring system block, '
        "and each feature's spokes fall at their own seeded longitudes.",
        when_absent="no variation of this feature's brightness",
    )

    @property
    def has_arc(self) -> bool:
        """Whether the structure limits the feature to an arc."""
        return self.lon_start_deg is not None

    def __post_init__(self) -> None:
        """Refuse half an arc, an empty or full-circle arc, and a taper that does not fit.

        Raises:
            RuleError: If a clump or kink width underflows to a zero standard deviation,
                only one end of the arc is set, the arc is 0 or 360 degrees long, a taper
                is set without an arc, or two tapers exceed the arc.
        """
        if (self.lon_start_deg is None) != (self.lon_end_deg is None):
            missing = 'lon_end_deg' if self.lon_end_deg is None else 'lon_start_deg'
            raise RuleError(
                'sets one end of the arc and not the other',
                at=(missing,),
                reads=('lon_start_deg', 'lon_end_deg'),
            )
        widths = [('clumps', i, c.fwhm_deg) for i, c in enumerate(self.clumps or ())]
        widths += [('kinks', i, k.fwhm_deg) for i, k in enumerate(self.kinks or ())]
        for name, index, fwhm in widths:
            if longitude_sigma(fwhm) <= 0.0:
                raise RuleError(
                    f'sets a width of {fwhm!r} degrees, so small that its Gaussian '
                    'standard deviation in radians underflows to zero; the width must be large '
                    'enough to give a positive standard deviation',
                    at=(name, index, 'fwhm_deg'),
                    reads=((name, index, 'fwhm_deg'),),
                )
        taper = float(declared_value(self, 'lon_taper_deg'))
        if not self.has_arc:
            if taper > 0.0:
                raise RuleError(
                    'tapers the ends of an arc, and the structure does not set an arc',
                    at=('lon_taper_deg',),
                    reads=('lon_taper_deg', 'lon_start_deg'),
                )
            return
        span = self.arc_span_deg
        if not 0.0 < span < 360.0:
            raise RuleError(
                'sets an arc of 0 or 360 degrees, after reducing each end modulo 360; an arc '
                'spans more than 0 and fewer than 360',
                at=('lon_end_deg',),
                reads=('lon_start_deg', 'lon_end_deg'),
            )
        if 2.0 * taper > span:
            raise RuleError(
                f'tapers both ends by {taper!r} degrees, more than fits in the {span!r} degree arc',
                at=('lon_taper_deg',),
                reads=('lon_taper_deg', 'lon_start_deg', 'lon_end_deg'),
            )

    @property
    def arc_span_deg(self) -> float:
        """The arc's length in degrees, 0 when the ends coincide modulo 360.

        Each end is reduced modulo 360 first, which is exact in floating point and cannot
        overflow, and then the difference is taken.  An end so close below a multiple of 360
        that it rounds onto it reduces to 360, and an arc of that length is refused.

        Returns:
            The prograde length from start to end, in degrees, from 0 to 360.
        """
        if self.lon_start_deg is None or self.lon_end_deg is None:
            return 360.0
        span = float(self.lon_end_deg) % 360.0 - float(self.lon_start_deg) % 360.0
        return span + 360.0 if span < 0.0 else span


@dataclass(frozen=True, kw_only=True)
class RingFeature(IdealizedRingFeature):
    """The keys every ``ring_system.features`` entry adds to its idealized keys.

    Each kind's member of :data:`RingFeatureEntry` extends both this type and the
    idealized member of its kind.

    Parameters:
        albedo: The feature's single-scattering albedo.
        phase_g: The feature's Henyey-Greenstein asymmetry, when it states one.
        dusty: Whether the feature scatters as dust does, forward as well as back.
        thickness_km: The feature's vertical thickness, in km.
        orbit_error: The planted error in the feature's orbit.
        shape_error: The planted error in the feature's width, optical depth, and profile.
        structure: The feature's arc, clumps, kinks, and brightness variation around the ring.
    """

    albedo: NonNeg | None = optional(
        'truth',
        "The feature's single-scattering albedo, times its normalization. The navigator's "
        'ring template is geometric and never reads it.',
        default=DEFAULT_RING_ALBEDO,
    )
    phase_g: Asymmetry | None = optional(
        'truth',
        "The feature's Henyey-Greenstein asymmetry, strictly between -1 and 1: negative "
        'backscatters and positive forward-scatters, as dust does.',
        when_absent=(
            "the G ring's three-term phase function for a dusty feature, and the main rings' "
            'power-law phase function, with index 1.8, for any other'
        ),
    )
    dusty: Bool | None = optional(
        'truth',
        'Whether the feature is a dusty ring, such as the F ring or the G ring, that scatters '
        'light forward as well as back. A dusty feature that leaves ``phase_g`` out scatters '
        'with the three-term Henyey-Greenstein fit of the G ring by Hedman and Stark (2015). '
        'A feature that sets ``phase_g`` keeps its one term.',
        default=False,
    )
    thickness_km: NonNeg | None = optional(
        'truth',
        "The feature's vertical thickness, in km, which shows when the ring plane is seen "
        'edge-on. The navigator never reads it.',
        when_absent="the ring system's ``thickness_km``, or zero when that is left out",
        editor=EditorHint(minimum=0.0, maximum=1.0e4, decimals=3),
        label='Thickness (km)',
    )
    orbit_error: RingFeatureOrbitError | None = optional(
        'truth',
        "The planted error in the feature's orbit, which the renderer applies and the "
        'navigator never sees.',
        when_absent='no error',
    )
    shape_error: RingFeatureShapeError | None = optional(
        'truth',
        "The planted error in the feature's radial shape: its optical depth, its band's "
        "width, its Gaussian envelope's width, and its tabulated envelope's samples. The "
        'renderer applies it and the navigator never sees it.',
        when_absent='no error',
    )
    structure: RingFeatureStructure | None = optional(
        'truth',
        "The feature's structure around the ring: an arc, clumps, kinks, and brightness "
        'variation. The renderer draws it and the navigator never sees it. An edge or a wave '
        'takes the kinks and the brightness variation only. A gap takes an arc, clumps, '
        'and kinks only, because a gap only removes optical depth from the features under '
        'it.',
        when_absent='the feature is uniform around the ring',
    )

    def __post_init__(self) -> None:
        """Refuse an orbit error that leaves the drawn orbit unphysical.

        The renderer draws the catalog orbit displaced by the error, so the error is in
        the orbit's unit, the drawn semimajor axis must stay positive, and the drawn
        eccentric amplitude, clamped at zero, below it.

        Raises:
            RuleError: If the error is in the other unit, the drawn semimajor axis is not
                positive, the drawn eccentric amplitude reaches it, or the drawn outer
                orbit of a band crosses its inner orbit.
        """
        super().__post_init__()
        self._check_structure()
        check_shape_error(self)
        error = self.orbit_error
        if error is None:
            self._check_outer_orbit_stays_outside(self.orbit.unit, 0.0, 0.0)
            return
        unit = self.orbit.unit
        other = 'px' if unit == 'km' else 'km'
        for stem in ('delta_a', 'delta_ae'):
            if getattr(error, f'{stem}_{other}') is not None:
                raise RuleError(
                    f'is in {other}, and the orbit gives its semimajor axis in {unit}; set '
                    f'{stem}_{unit} instead',
                    at=('orbit_error', f'{stem}_{other}'),
                    reads=(('orbit', f'a_{unit}'), ('orbit_error', f'{stem}_{other}')),
                )
        for index, mode in enumerate(error.extra_modes or ()):
            if getattr(mode, f'amp_{other}') is not None:
                raise RuleError(
                    f'is in {other}, and the orbit gives its semimajor axis in {unit}; set '
                    f'amp_{unit} instead',
                    at=('orbit_error', 'extra_modes', index, f'amp_{other}'),
                    reads=(
                        ('orbit', f'a_{unit}'),
                        ('orbit_error', 'extra_modes', index, f'amp_{other}'),
                    ),
                )
        a = self.orbit.a
        delta_a, delta_ae = error.deltas(unit)
        effective_a = a + delta_a
        if effective_a <= 0.0:
            raise RuleError(
                f'pushes the effective semimajor axis to {effective_a!r} (catalog a_{unit} = '
                f'{a!r}); the rendered orbit needs a positive semimajor axis',
                at=('orbit_error', f'delta_a_{unit}'),
                reads=(('orbit', f'a_{unit}'), ('orbit_error', f'delta_a_{unit}')),
            )
        # The renderer clamps a negative drawn ae at a circular edge, so only the upper
        # bound can go out of domain.
        effective_ae = max(0.0, self.orbit.ae + delta_ae)
        if effective_ae >= effective_a:
            raise RuleError(
                f'pushes the effective eccentric amplitude to {effective_ae!r} {unit} with '
                f'effective semimajor axis {effective_a!r} {unit}; the rendered edge '
                f'eccentricity ae_{unit}/a_{unit} must stay below 1',
                at=('orbit_error',),
                reads=(
                    ('orbit', f'a_{unit}'),
                    ('orbit', f'ae_{unit}'),
                    ('orbit_error', f'delta_a_{unit}'),
                    ('orbit_error', f'delta_ae_{unit}'),
                ),
            )
        self._check_outer_orbit_stays_outside(unit, delta_a, delta_ae)

    def _check_structure(self) -> None:
        """Refuse structure a kind cannot show, and a kink in the other unit.

        Raises:
            RuleError: If an edge or a wave sets an arc or clumps, a gap sets a brightness
                variation, or a kink gives its amplitude in the unit the orbit does not use.
        """
        structure = self.structure
        if structure is None:
            return
        if self.kind == 'gap' and structure.azimuthal is not None:
            raise RuleError(
                'sets azimuthal on a gap; a gap only removes optical depth from the '
                'features under it, and the light inside it belongs to those features; '
                'set azimuthal on a ringlet, envelope, or ramp',
                at=('structure', 'azimuthal'),
                reads=('kind', ('structure', 'azimuthal')),
            )
        if self.kind in _KINDS_WITHOUT_ARCS:
            for key in ('lon_start_deg', 'clumps', 'clump_population'):
                if getattr(structure, key) is not None:
                    raise RuleError(
                        f'sets {key} on a {self.kind}, a single edge or a wave train '
                        'launched from one, which lacks a radial band to select; set it on '
                        'a ringlet, gap, ramp, or envelope',
                        at=('structure', key),
                        reads=('kind', ('structure', key)),
                    )
        unit = self.orbit.unit
        other = 'px' if unit == 'km' else 'km'
        for index, kink in enumerate(structure.kinks or ()):
            if getattr(kink, f'amp_{other}') is not None:
                raise RuleError(
                    f'is in {other}, and the orbit gives its semimajor axis in {unit}; set '
                    f'amp_{unit} instead',
                    at=('structure', 'kinks', index, f'amp_{other}'),
                    reads=(('orbit', f'a_{unit}'), ('structure', 'kinks', index, f'amp_{other}')),
                )
        population = structure.kink_population
        if population is not None and getattr(population, f'amp_{unit}') is None:
            raise RuleError(
                f'is in {other}, and the orbit gives its semimajor axis in {unit}; set '
                f'amp_{unit} instead',
                at=('structure', 'kink_population', f'amp_{other}'),
                reads=(('orbit', f'a_{unit}'), ('structure', 'kink_population', f'amp_{other}')),
            )

    def _check_outer_orbit_stays_outside(
        self, unit: RadialUnit, delta_a: float, delta_ae: float
    ) -> None:
        """Refuse a band whose drawn outer orbit crosses its drawn inner orbit.

        Each edge is drawn from its catalog orbit displaced by the same planted error, with
        its eccentric amplitude clamped at zero, so the clamp, or an outer orbit that was
        already closer than its eccentricities allow, can draw the outer edge inside the
        inner one.  The check covers only the base ellipses at the ring epoch, one degree of
        longitude at a time, with no precession and no modes.  A band whose edges precess at
        different rates can still cross at the observation time, and the feature has no
        access to that time to check it.

        Parameters:
            unit: The unit of the orbits and of the error.
            delta_a: The planted error in the semimajor axis, in ``unit``.
            delta_ae: The planted error in the eccentric amplitude, in ``unit``.

        Raises:
            RuleError: If the drawn outer edge is not outside the drawn inner edge at every
                sampled longitude.
        """
        # Only the ringlet and gap members carry an outer orbit; the other kinds are
        # one edge, with nothing to cross.
        outer = getattr(self, 'outer_orbit', None)
        if outer is None:
            return
        error = self.orbit_error
        shift = 0.0 if error is None else float(declared_value(error, 'delta_long_peri_deg'))
        width_error = self.shape_error
        outer_delta = 0.0
        if width_error is not None:
            given = getattr(width_error, f'delta_width_{unit}')
            outer_delta = 0.0 if given is None else float(given)
        gap = min(
            self._drawn_radius(outer, longitude, delta_a + outer_delta, delta_ae, shift)
            - self._drawn_radius(self.orbit, longitude, delta_a, delta_ae, shift)
            for longitude in range(360)
        )
        if gap < -_CROSSING_TOLERANCE * self.orbit.a:
            name = f'band {self.name!r}' if self.name is not None else 'band'
            raise RuleError(
                f'draws its outer orbit inside its inner orbit: the {name} is {gap:.3g} {unit} '
                f'wide at its narrowest after the planted orbit_error and shape_error are '
                f'applied; give the outer orbit a larger semimajor axis or the errors a smaller '
                f'eccentric amplitude or width change',
                at=('outer_orbit',),
                reads=(
                    ('orbit', f'a_{unit}'),
                    ('outer_orbit', f'a_{unit}'),
                    ('orbit_error', f'delta_ae_{unit}'),
                    ('shape_error', f'delta_width_{unit}'),
                ),
            )

    @staticmethod
    def _drawn_radius(
        orbit: RingFeatureOrbit,
        longitude_deg: float,
        delta_a: float,
        delta_ae: float,
        shift_deg: float,
    ) -> float:
        """The radius of an orbit, as drawn, at a longitude at the ring epoch.

        Parameters:
            orbit: The catalog orbit.
            longitude_deg: The ring-plane longitude, in degrees.
            delta_a: The planted error in the semimajor axis.
            delta_ae: The planted error in the eccentric amplitude.
            shift_deg: The planted error in the pericenter longitude, in degrees.

        Returns:
            The drawn radius, in the orbit's unit.
        """
        return compute_edge_radius_at_angle(
            math.radians(longitude_deg),
            a=orbit.a + delta_a,
            ae=max(0.0, orbit.ae + delta_ae),
            long_peri=float(declared_value(orbit, 'long_peri_deg')) + shift_deg,
            rate_peri=0.0,
            epoch=0.0,
            time=0.0,
        )


@dataclass(frozen=True, kw_only=True)
class RingFeatureRinglet(IdealizedRingFeatureRinglet, RingFeature):
    """A whole ringlet entry: its idealized keys and its truth keys."""


@dataclass(frozen=True, kw_only=True)
class RingFeatureGap(IdealizedRingFeatureGap, RingFeature):
    """A whole gap entry: its idealized keys and its truth keys."""


@dataclass(frozen=True, kw_only=True)
class RingFeatureEdge(IdealizedRingFeatureEdge, RingFeature):
    """A whole edge entry: its idealized keys and its truth keys."""


@dataclass(frozen=True, kw_only=True)
class RingFeatureRamp(IdealizedRingFeatureRamp, RingFeature):
    """A whole ramp entry: its idealized keys and its truth keys."""


@dataclass(frozen=True, kw_only=True)
class RingFeatureWave(IdealizedRingFeatureWave, RingFeature):
    """A whole density-wave entry: its idealized keys and its truth keys."""


@dataclass(frozen=True, kw_only=True)
class RingFeatureEnvelope(IdealizedRingFeatureEnvelope, RingFeature):
    """A whole smooth-envelope entry: its idealized keys and its truth keys."""


#: One whole ``ring_system.features`` entry, picked by its kind.
RingFeatureEntry = Annotated[
    RingFeatureRinglet
    | RingFeatureGap
    | RingFeatureEdge
    | RingFeatureRamp
    | RingFeatureWave
    | RingFeatureEnvelope,
    tagged('kind'),
]


@dataclass(frozen=True, kw_only=True)
class RingMoonletPropeller:
    """A propeller: two lobes of disturbed optical depth beside a moonlet.

    Parameters:
        length_deg: The lobes' extent in longitude, in degrees.
        width_px: The lobes' radial offset from the moonlet, in ring-plane pixels.
        contrast: The lobes' fractional change in optical depth.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    length_deg: Positive = required(
        'truth',
        "The lobes' extent in longitude, in degrees.",
    )
    width_px: Positive = required(
        'truth',
        "The lobes' radial offset from the moonlet, in ring-plane pixels.",
    )
    contrast: Float = required(
        'truth',
        "The lobes' fractional change in optical depth.",
    )


@dataclass(frozen=True, kw_only=True)
class RingMoonlet:
    """An opaque moonlet embedded in the ring plane.

    Parameters:
        a_px: The moonlet's orbit radius, in ring-plane pixels.
        lam_deg: The moonlet's longitude, in degrees.
        amplitude: The moonlet's brightness.
        radius_px: The radius of the moonlet's disc, in image pixels.
        propeller: The propeller the moonlet stirs up.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    a_px: Positive = required(
        'truth',
        ring_key_sentence('ring_system.moonlets', 'a_px'),
        label='Semimajor axis (px)',
    )
    lam_deg: Float = required(
        'truth',
        "The moonlet's longitude, in degrees from the ascending node.",
        label='Longitude (deg)',
    )
    amplitude: NonNeg = required(
        'truth',
        "The moonlet's brightness, in the ring's normalized signal units.",
    )
    radius_px: Positive | None = optional(
        'truth',
        "The radius of the moonlet's disc, in image pixels: the disc is drawn on the sky, "
        "so it isn't foreshortened.",
        default=DEFAULT_MOONLET_RADIUS_PX,
    )
    propeller: RingMoonletPropeller | None = optional(
        'truth',
        'Two lobes of disturbed optical depth beside the moonlet.',
        when_absent='no propeller',
    )


@dataclass(frozen=True, kw_only=True)
class RingSystem(IdealizedRingSystem):
    """A whole ``ring_system`` block: the idealized keys and the keys only the test knows.

    Parameters:
        features: The radial optical-depth features, with their truth keys.
        thickness_km: The vertical thickness of a feature that sets none.
        azimuthal: The brightness structure in longitude.
        moonlets: The moonlets embedded in the ring plane.
    """

    features: tuple[RingFeatureEntry, ...] | None = optional(
        'idealized',
        'The radial optical-depth features, each a mapping picked by its ``kind``.',
        when_absent='no features',
    )
    thickness_km: NonNeg | None = optional(
        'truth',
        'The vertical thickness, in km, of every feature that sets none of its own. It '
        'decides how wide a ring plane seen edge-on draws, and how bright the plane is when '
        'the Sun is in it. The navigator never reads it.',
        when_absent='a plane of zero thickness',
        editor=EditorHint(minimum=0.0, maximum=1.0e4, decimals=3),
        label='Thickness (km)',
    )
    azimuthal: RingAzimuthal | None = optional(
        'truth',
        'Brightness structure in longitude that crosses the navigable edges: a '
        'modulation and spokes.',
        when_absent='no azimuthal structure',
    )
    moonlets: tuple[RingMoonlet, ...] | None = optional(
        'truth',
        'Opaque moonlets embedded in the ring plane, each with an optional propeller.',
        when_absent='no moonlets',
    )

    def __post_init__(self) -> None:
        """Refuse two features that share a name.

        A feature's name keys the navigator's model of it, and an unnamed feature takes
        its positional name, so two features with one name, compared without regard to
        case, would collide.

        Raises:
            RuleError: If two features share a name.
        """
        super().__post_init__()
        seen: dict[str, int] = {}
        for index, feature in enumerate(self.features or ()):
            name = feature.name_at(index).upper()
            if name in seen:
                raise RuleError(
                    f'shares the effective name {name!r} with features[{seen[name]}] (names '
                    f'are compared without regard to case, and an unnamed feature takes its '
                    f'positional RING-FEATURE-<n> name); give each feature its own name',
                    at=('features', index),
                )
            seen[name] = index


def drawn_ring_system(ring_system: RingSystem, *, random_seed: int) -> RingSystem:
    """The ring system with each feature's clump and kink populations drawn into entries.

    Each feature draws its clumps from a random stream of its own, set by the scene's seed
    and the feature's position in the list, and its kinks from a second stream.  Both
    streams differ from the spoke field's, so adding spokes leaves the drawn entries as
    they are.  The drawn entries follow the listed ones, and the population keys are
    dropped.  The feature is built again, so every check of the structure covers the drawn
    entries as well.  The scene checks the drawn orbits at its own time.  The renderer and
    the frame's truth record read this system.

    Parameters:
        ring_system: The scene's ring system.
        random_seed: The scene's ``random_seed``.

    Returns:
        The ring system itself when no feature has a population, and otherwise a copy with
        each population replaced by the entries it drew.

    Raises:
        RuleError: If a drawn entry breaks a rule of its feature.  The key path is relative
            to the ring system.
    """
    features = ring_system.features or ()
    drawn: list[RingFeatureEntry] = []
    for index, feature in enumerate(features):
        structure = feature.structure
        if structure is None or (
            structure.clump_population is None and structure.kink_population is None
        ):
            drawn.append(feature)
            continue
        clumps = tuple(structure.clumps or ())
        kinks = tuple(structure.kinks or ())
        if structure.clump_population is not None:
            rng = np.random.default_rng(
                derive_effect_seed(random_seed, f'scene_radiance/ring_system/clumps/{index}')
            )
            clumps += draw_clumps(structure.clump_population, rng)
        if structure.kink_population is not None:
            rng = np.random.default_rng(
                derive_effect_seed(random_seed, f'scene_radiance/ring_system/kinks/{index}')
            )
            kinks += draw_kinks(structure.kink_population, rng, unit=feature.orbit.unit)
        resolved = replace(
            structure,
            clumps=clumps or None,
            kinks=kinks or None,
            clump_population=None,
            kink_population=None,
        )
        try:
            drawn.append(replace(feature, structure=resolved))
        except RuleError as error:
            raise RuleError(
                str(error),
                at=('features', index, *error.at),
                reads=tuple(('features', index, *keys) for keys in error.reads),
            ) from error
    if all(new is old for new, old in zip(drawn, features, strict=True)):
        return ring_system
    return replace(ring_system, features=tuple(drawn))
