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

from dataclasses import dataclass
from typing import Annotated

from spindoctor.schema import (
    SCHEMA_CONFIG,
    Float,
    NonNeg,
    Positive,
    PositiveInt,
    RuleError,
    Unit,
    tagged,
)
from spindoctor.sim.scene.declare import Asymmetry, EditorHint, optional, required
from spindoctor.sim.scene.fields import ring_key_sentence
from spindoctor.sim.scene.idealized_ring import (
    IdealizedRingFeature,
    IdealizedRingFeatureEdge,
    IdealizedRingFeatureGap,
    IdealizedRingFeatureRamp,
    IdealizedRingFeatureRinglet,
    IdealizedRingFeatureWave,
    IdealizedRingSystem,
)
from spindoctor.sim.scene.idealized_ring_orbit import RadialUnit

__all__ = [
    'DEFAULT_MODULATION_M',
    'DEFAULT_MOONLET_RADIUS_PX',
    'DEFAULT_RING_ALBEDO',
    'DEFAULT_RING_PHASE_G',
    'RingAzimuthal',
    'RingAzimuthalModulation',
    'RingAzimuthalShadow',
    'RingAzimuthalSpokes',
    'RingFeature',
    'RingFeatureEdge',
    'RingFeatureEntry',
    'RingFeatureGap',
    'RingFeatureOrbitError',
    'RingFeatureRamp',
    'RingFeatureRinglet',
    'RingFeatureWave',
    'RingMoonlet',
    'RingMoonletPropeller',
    'RingSystem',
]

#: The single-scattering albedo (times its normalization) of a feature that leaves
#: ``albedo`` out; dusty features set higher values.
DEFAULT_RING_ALBEDO = 0.5
#: The Henyey-Greenstein asymmetry of a feature that leaves ``phase_g`` out: the main
#: rings' backscatter; dusty features set about +0.6.
DEFAULT_RING_PHASE_G = -0.3
#: The azimuthal wavenumber of a brightness modulation that leaves ``m`` out.
DEFAULT_MODULATION_M = 1
#: The radius, in image pixels, of the disc of a moonlet that leaves ``radius_px`` out.
DEFAULT_MOONLET_RADIUS_PX = 1.0

_MODULATION = 'ring_system.azimuthal.modulation'
_SPOKES = 'ring_system.azimuthal.spokes'


@dataclass(frozen=True, kw_only=True)
class RingFeatureOrbitError:
    """The planted error in a feature's orbit, which the renderer applies alone.

    The navigator predicts from the catalog orbit and sees the misplacement only in the
    frame.

    Parameters:
        delta_a_px: The error in the semimajor axis, in ring-plane pixels.
        delta_a_km: The error in the semimajor axis, in km.
        delta_ae_px: The error in ``ae_px``, in ring-plane pixels.
        delta_ae_km: The error in ``ae_km``, in km.
        delta_long_peri_deg: The error in the pericenter longitude, in degrees.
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


@dataclass(frozen=True, kw_only=True)
class RingFeature(IdealizedRingFeature):
    """The keys every ``ring_system.features`` entry adds to its idealized keys.

    Each kind's member of :data:`RingFeatureEntry` extends both this type and the
    idealized member of its kind.

    Parameters:
        albedo: The feature's single-scattering albedo.
        phase_g: The feature's Henyey-Greenstein asymmetry.
        orbit_error: The planted error in the feature's orbit.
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
        'backscatters, as the main rings do, and positive forward-scatters, as dust does.',
        default=DEFAULT_RING_PHASE_G,
    )
    orbit_error: RingFeatureOrbitError | None = optional(
        'truth',
        "The planted error in the feature's orbit, which the renderer applies and the "
        'navigator never sees.',
        when_absent='no error',
    )

    def __post_init__(self) -> None:
        """Refuse an orbit error that leaves the drawn orbit unphysical.

        The renderer draws the catalog orbit displaced by the error, so the error is in
        the orbit's unit, the drawn semimajor axis must stay positive, and the drawn
        eccentric amplitude, clamped at zero, below it.

        Raises:
            RuleError: If the error is in the other unit, the drawn semimajor axis is not
                positive, or the drawn eccentric amplitude reaches it.
        """
        super().__post_init__()
        error = self.orbit_error
        if error is None:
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


#: One whole ``ring_system.features`` entry, picked by its kind.
RingFeatureEntry = Annotated[
    RingFeatureRinglet | RingFeatureGap | RingFeatureEdge | RingFeatureRamp | RingFeatureWave,
    tagged('kind'),
]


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
class RingAzimuthalShadow:
    """The planet's shadow on the rings: a darkened wedge of longitude.

    Parameters:
        start_deg: The wedge's starting longitude, in degrees.
        extent_deg: The wedge's extent in longitude, in degrees.
        darkness: The fraction of the brightness the shadow takes away.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    start_deg: Float | None = optional(
        'truth',
        "The wedge's starting longitude, in degrees from the ascending node.",
        default=0.0,
    )
    extent_deg: Positive = required(
        'truth',
        "The wedge's extent in longitude, in degrees.",
    )
    darkness: Unit = required(
        'truth',
        'The fraction of the brightness the shadow takes away; 1 is black.',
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
    """Brightness structure in longitude, which scales the light and never the depth.

    Parameters:
        modulation: A low-frequency brightness modulation.
        shadow: The planet's shadow.
        spokes: A seeded field of spokes.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    modulation: RingAzimuthalModulation | None = optional(
        'truth',
        'A low-frequency brightness modulation in longitude.',
        when_absent='no modulation',
    )
    shadow: RingAzimuthalShadow | None = optional(
        'truth',
        "The planet's shadow: a darkened wedge of longitude.",
        when_absent='no shadow',
    )
    spokes: RingAzimuthalSpokes | None = optional(
        'truth',
        'A seeded field of spokes between two radii.',
        when_absent='no spokes',
    )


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
        azimuthal: The brightness structure in longitude.
        moonlets: The moonlets embedded in the ring plane.
    """

    features: tuple[RingFeatureEntry, ...] | None = optional(
        'idealized',
        'The radial optical-depth features, each a mapping picked by its ``kind``.',
        when_absent='no features',
    )
    azimuthal: RingAzimuthal | None = optional(
        'truth',
        'Brightness structure in longitude that crosses the navigable edges: a '
        "modulation, the planet's shadow, and spokes.",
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
