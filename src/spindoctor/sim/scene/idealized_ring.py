"""The idealized types of a scene's ``ring_system`` block, which a real pipeline knows.

:class:`IdealizedRingSystem` holds the ring system's shared projection geometry, its
range and pixel scale, its phase angle, and its list of radial optical-depth features.
Each feature is one member of a tagged union on its ``kind``
(:data:`IdealizedRingFeatureEntry`): every member takes the keys of
:class:`IdealizedRingFeature`, its catalog orbit and optical depth, and adds the radial
shape keys its kind draws.  A shape key on a kind that does not draw it is an unknown
key of that kind.  The truth-bearing types
(:mod:`spindoctor.sim.scene.truth_ring`) extend these with the photometry, the planted
orbit error, and the clutter the navigator is never told about.

:data:`RING_KIND_SHAPE_KEYS` and :data:`RING_SHAPE_KEYS` are read from the members, so
the scene editor's kind switch follows the types.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Annotated, Any, Literal, cast, get_args, get_type_hints

from pydantic import AfterValidator

from spindoctor.schema import (
    SCHEMA_CONFIG,
    Bool,
    Float,
    Int,
    NonNeg,
    Positive,
    RuleError,
    Str,
    tagged,
)
from spindoctor.sim.scene.declare import (
    EditorHint,
    FloatWithin,
    IntWithin,
    declaration_of,
    optional,
    required,
)
from spindoctor.sim.scene.fields import RING_SIDE_DEFAULTS, ring_key_sentence

__all__ = [
    'DEFAULT_RING_KM_PER_PIXEL',
    'RING_EDGE_WAVE_DAMPING_MAX_DEG',
    'RING_FEATURE_KINDS',
    'RING_KIND_SHAPE_KEYS',
    'RING_SHAPE_KEYS',
    'EdgeWaveDamping',
    'IdealizedRingFeature',
    'IdealizedRingFeatureEdge',
    'IdealizedRingFeatureEntry',
    'IdealizedRingFeatureGap',
    'IdealizedRingFeatureRamp',
    'IdealizedRingFeatureRinglet',
    'IdealizedRingFeatureWave',
    'IdealizedRingSystem',
    'ModeWavenumber',
    'OpeningAngle',
    'PhaseAngle',
    'RingFeatureEdgeWave',
    'RingFeatureKind',
    'RingFeatureOrbit',
    'RingFeatureOrbitMode',
    'RingFeatureOrbitSigma',
    'RingSide',
    'RingSystemGeometry',
]

#: The radial profile a ring feature draws.
RingFeatureKind = Literal['ringlet', 'gap', 'edge', 'ramp', 'wave']
#: Every ring feature kind.
RING_FEATURE_KINDS: tuple[str, ...] = get_args(RingFeatureKind)
#: The side of its orbit a one-sided feature fills.
RingSide = Literal['in', 'out']

#: The km per ring-plane pixel of a ring system that leaves ``km_per_pixel`` out.
DEFAULT_RING_KM_PER_PIXEL = 1.0

# The edge-wave longitude difference is taken modulo 2*pi, so just upstream of the
# launch longitude the wave carries a wrap-seam residual of amp_px * exp(-2*pi/damping)
# with the damping in radians.  Capping the damping at 2 radians, 360/pi degrees (about
# 114.59), bounds that residual at exp(-pi), about 4.3% of amp_px, keeping the seam
# visually negligible.
RING_EDGE_WAVE_DAMPING_MAX_DEG: float = 360.0 / math.pi

#: A ring-plane opening angle, in degrees: 0 is edge-on, and 90 is face-on.
OpeningAngle = Annotated[Float, AfterValidator(FloatWithin(-90.0, 90.0, low_open=True))]
#: A phase angle, in degrees.
PhaseAngle = Annotated[Float, AfterValidator(FloatWithin(0.0, 180.0))]
#: The azimuthal e-folding length of an edge wave, in degrees of downstream longitude.
EdgeWaveDamping = Annotated[
    Float, AfterValidator(FloatWithin(0.0, RING_EDGE_WAVE_DAMPING_MAX_DEG, low_open=True))
]
#: An m-mode's azimuthal wavenumber: mode 1 is the base ellipse, so a mode is at least 2.
ModeWavenumber = Annotated[Int, AfterValidator(IntWithin(2))]

_FEATURES = 'ring_system.features'
_ORBIT = 'ring_system.features.orbit'
_MODES = 'ring_system.features.orbit.modes'
_EDGE_WAVE = 'ring_system.features.orbit.edge_wave'


@dataclass(frozen=True, kw_only=True)
class RingSystemGeometry:
    """The ring plane's projection onto the frame, which both sides project through.

    Parameters:
        center_v: The ring system center's v, in pixels.
        center_u: The ring system center's u, in pixels.
        opening_deg_obs: The ring plane's opening angle toward the observer, in degrees.
        opening_deg_sun: The ring plane's opening angle toward the Sun, in degrees.
        node_deg: The sky position angle of the ascending node, in degrees.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    center_v: Float | None = optional(
        'idealized',
        "The ring system center's v, in pixels, as a pixel corner.",
        when_absent='the frame center',
        editor=EditorHint(minimum=-1.0e6, maximum=1.0e6, decimals=1),
        label='Center v (px, pixel corner)',
    )
    center_u: Float | None = optional(
        'idealized',
        "The ring system center's u, in pixels, as a pixel corner.",
        when_absent='the frame center',
        editor=EditorHint(minimum=-1.0e6, maximum=1.0e6, decimals=1),
        label='Center u (px, pixel corner)',
    )
    opening_deg_obs: OpeningAngle = required(
        'idealized',
        "The ring plane's opening angle toward the observer, in degrees, in (-90, 90]. "
        'Zero is edge-on and draws nothing; it has no default, since 90 would draw '
        'sky-plane circles.',
        editor=EditorHint(minimum=-89.9, maximum=90.0, decimals=1),
        label='Opening angle to observer (deg)',
    )
    opening_deg_sun: OpeningAngle = required(
        'idealized',
        "The ring plane's opening angle toward the Sun, in degrees, in (-90, 90]. A sign "
        "opposite the observer's lights the far side, so moderate optical depths glow "
        'and high ones go dark.',
        editor=EditorHint(minimum=-89.9, maximum=90.0, decimals=1),
        label='Opening angle to Sun (deg)',
    )
    node_deg: Float | None = optional(
        'idealized',
        'The sky position angle of the ascending node, in degrees. Every ring-plane '
        'longitude is measured from it.',
        default=0.0,
        editor=EditorHint(minimum=-360.0, maximum=360.0, decimals=1),
        label='Ascending node (deg)',
    )

    def center_vu(self, frame_shape_vu: tuple[int, int]) -> tuple[float, float]:
        """The ring system center, in pixel corner coordinates, at the frame center when unset.

        Parameters:
            frame_shape_vu: The frame's ``(v, u)`` size, in pixels.

        Returns:
            ``(center_v, center_u)``; an axis left out of the block is half the frame's
            size on that axis.
        """
        return (
            float(frame_shape_vu[0] / 2.0 if self.center_v is None else self.center_v),
            float(frame_shape_vu[1] / 2.0 if self.center_u is None else self.center_u),
        )


@dataclass(frozen=True, kw_only=True)
class RingFeatureOrbitMode:
    """One m-mode of a feature's orbit: an m-lobed radial distortion of its edge.

    Parameters:
        m: The mode's azimuthal wavenumber.
        amp_px: The mode's radial amplitude, in ring-plane pixels.
        peri_deg: The longitude of one of the mode's pericenters, in degrees.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    m: ModeWavenumber = required(
        'idealized',
        "The mode's azimuthal wavenumber, at least 2: mode 1 is the orbit's base ellipse.",
        editor=EditorHint(minimum=2, maximum=50),
        label='Wavenumber m',
    )
    amp_px: NonNeg | None = optional(
        'idealized',
        ring_key_sentence(_MODES, 'amp_px'),
        default=0.0,
    )
    peri_deg: Float | None = optional(
        'idealized',
        ring_key_sentence(_MODES, 'peri_deg'),
        default=0.0,
    )


@dataclass(frozen=True, kw_only=True)
class RingFeatureEdgeWave:
    """A satellite-driven edge wave: an azimuthal wave on the edge, damped downstream.

    Parameters:
        amp_px: The wave's radial amplitude at its launch longitude, in ring-plane pixels.
        wavelength_px: The wave's azimuthal wavelength, in ring-plane pixels.
        edge_wave_damping_deg: The wave's azimuthal e-folding length, in degrees.
        lam0_deg: The wave's launch longitude, in degrees.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    amp_px: NonNeg | None = optional(
        'idealized',
        ring_key_sentence(_EDGE_WAVE, 'amp_px'),
        default=0.0,
    )
    wavelength_px: Positive = required(
        'idealized',
        ring_key_sentence(_EDGE_WAVE, 'wavelength_px'),
    )
    edge_wave_damping_deg: EdgeWaveDamping = required(
        'idealized',
        ring_key_sentence(
            _EDGE_WAVE,
            'edge_wave_damping_deg',
            more='It is at most 360/pi, about 114.59: the longitude wraps, and just upstream of '
            'the launch longitude the wave leaves a residual of amp_px times '
            'exp(-360/edge_wave_damping_deg), which the cap holds to exp(-pi), about 4.3% '
            'of amp_px.',
        ),
    )
    lam0_deg: Float | None = optional(
        'idealized',
        ring_key_sentence(_EDGE_WAVE, 'lam0_deg'),
        default=0.0,
    )


@dataclass(frozen=True, kw_only=True)
class RingFeatureOrbit:
    """A feature's catalog orbit: a precessing ellipse, its m-modes, and an edge wave.

    Every orbital angle is a ring-plane longitude measured from the ascending node.

    Parameters:
        a_px: The semimajor axis, in ring-plane pixels.
        ae_px: The eccentricity times the semimajor axis, in ring-plane pixels.
        long_peri_deg: The pericenter longitude, in degrees.
        rate_peri_deg_per_day: The pericenter precession rate, in degrees per day.
        modes: The orbit's m-modes.
        edge_wave: The orbit's edge wave.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    a_px: Positive = required(
        'idealized',
        ring_key_sentence(_ORBIT, 'a_px'),
        editor=EditorHint(minimum=0.1, maximum=1.0e6, decimals=1),
        label='Semimajor axis (px)',
    )
    ae_px: NonNeg | None = optional(
        'idealized',
        ring_key_sentence(
            _ORBIT,
            'ae_px',
            more='It is less than ``a_px``, so the edge is a closed ellipse.',
        ),
        default=0.0,
        editor=EditorHint(minimum=0.0, maximum=1.0e5, decimals=2),
        label='Eccentric amplitude ae (px)',
    )
    long_peri_deg: Float | None = optional(
        'idealized',
        ring_key_sentence(_ORBIT, 'long_peri_deg'),
        default=0.0,
        editor=EditorHint(minimum=-360.0, maximum=360.0, decimals=1),
        label='Pericenter longitude (deg)',
    )
    rate_peri_deg_per_day: Float | None = optional(
        'idealized',
        ring_key_sentence(
            _ORBIT,
            'rate_peri_deg_per_day',
            more="The pericenter moves at this rate over the time from the scene's "
            '``ring_epoch`` to its ``time``.',
        ),
        default=0.0,
        editor=EditorHint(minimum=-1000.0, maximum=1000.0, decimals=3),
        label='Pericenter rate (deg/day)',
    )
    modes: tuple[RingFeatureOrbitMode, ...] | None = optional(
        'idealized',
        'The m-modes of the edge, each an m-lobed radial distortion fixed in longitude.',
        when_absent='no modes',
    )
    edge_wave: RingFeatureEdgeWave | None = optional(
        'idealized',
        'A satellite-driven wave on the edge, damped downstream of its launch longitude.',
        when_absent='no edge wave',
    )

    def __post_init__(self) -> None:
        """Refuse an eccentric amplitude that reaches the semimajor axis.

        Raises:
            RuleError: If ``ae_px`` is not less than ``a_px``.
        """
        if self.ae_px is not None and self.ae_px >= self.a_px:
            raise RuleError(
                f'must be less than a_px (the edge eccentricity ae_px/a_px must stay below 1 '
                f'for a closed elliptical edge); got ae_px = {self.ae_px!r} with a_px = '
                f'{self.a_px!r}',
                at=('ae_px',),
                reads=('a_px', 'ae_px'),
            )


@dataclass(frozen=True, kw_only=True)
class RingFeatureOrbitSigma:
    """The orbit uncertainty the navigator is told: the error bars, never the errors.

    Parameters:
        sigma_a_px: The 1-sigma uncertainty of the semimajor axis, in ring-plane pixels.
        sigma_ae_px: The 1-sigma uncertainty of ``ae_px``, in ring-plane pixels.
        sigma_long_peri_deg: The 1-sigma uncertainty of the pericenter longitude, in
            degrees.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    sigma_a_px: NonNeg | None = optional(
        'idealized',
        'The 1-sigma uncertainty of the semimajor axis, in ring-plane pixels.',
        default=0.0,
        label='Sigma a (px)',
    )
    sigma_ae_px: NonNeg | None = optional(
        'idealized',
        'The 1-sigma uncertainty of ``ae_px``, in ring-plane pixels.',
        default=0.0,
        label='Sigma ae (px)',
    )
    sigma_long_peri_deg: NonNeg | None = optional(
        'idealized',
        'The 1-sigma uncertainty of the pericenter longitude, in degrees.',
        default=0.0,
        label='Sigma pericenter longitude (deg)',
    )


def _kind(kind: str) -> Any:
    """Declare a feature member's ``kind``, the tag that picks the member."""
    return required(
        'idealized',
        f'The radial profile the feature draws: ``{kind}``. The kind decides which radial '
        'shape keys the feature takes.',
    )


@dataclass(frozen=True, kw_only=True)
class IdealizedRingFeature:
    """The keys every ``ring_system.features`` entry takes that a pipeline could know.

    Each kind's member of :data:`IdealizedRingFeatureEntry` extends this type with the
    radial shape keys it draws.

    Parameters:
        kind: The radial profile the feature draws.
        name: The feature's name.
        tau: The feature's optical depth.
        orbit: The feature's catalog orbit.
        navigable: Whether the navigator is told about the feature.
        declared_orbit_sigma: The orbit uncertainty the navigator is told.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    kind: RingFeatureKind = required(
        'idealized',
        'The radial profile the feature draws, which decides which radial shape keys it takes.',
    )
    name: Str | None = optional(
        'idealized',
        "The feature's name, which keys its navigator model. Two features may not share a "
        'name, compared without regard to case.',
        when_absent="``RING-FEATURE-<n>``, where n is the entry's position counting from 1",
    )
    tau: NonNeg = required(
        'idealized',
        "The feature's normal optical depth. A gap subtracts it from the features it "
        "crosses, and a wave's negative lobes subtract too; the sum is clipped at zero.",
        editor=EditorHint(minimum=0.0, maximum=100.0, decimals=3),
        label='Optical depth tau',
    )
    orbit: RingFeatureOrbit = required(
        'idealized',
        "The feature's catalog orbit, which both sides read.",
    )
    navigable: Bool | None = optional(
        'idealized',
        'Whether the navigator is told about the feature. A feature left false is drawn '
        "but left out of the navigator's view, so every feature the navigator sees has it "
        'true.',
        default=False,
    )
    declared_orbit_sigma: RingFeatureOrbitSigma | None = optional(
        'idealized',
        'The orbit uncertainty the navigator is told: the error bars of the catalog orbit, '
        'never the planted error.',
        when_absent='no uncertainty',
    )

    def name_at(self, index: int) -> str:
        """The feature's name, or the name an unnamed feature takes from its position.

        Parameters:
            index: The entry's zero-based position in the ``features`` list.

        Returns:
            ``name``, or ``RING-FEATURE-<index + 1>`` when the entry leaves it out.
        """
        return f'RING-FEATURE-{index + 1}' if self.name is None else self.name


@dataclass(frozen=True, kw_only=True)
class IdealizedRingFeatureRinglet(IdealizedRingFeature):
    """A ringlet: ``tau`` across a band from the orbit outward.

    Parameters:
        kind: ``ringlet``.
        width_px: The band's radial width, in ring-plane pixels.
    """

    kind: Literal['ringlet'] = _kind('ringlet')
    width_px: Positive = required(
        'idealized',
        ring_key_sentence(_FEATURES, 'width_px'),
        editor=EditorHint(minimum=0.1, maximum=10000.0, decimals=1),
    )


@dataclass(frozen=True, kw_only=True)
class IdealizedRingFeatureGap(IdealizedRingFeature):
    """A gap: ``tau`` taken away across a band from the orbit outward.

    Parameters:
        kind: ``gap``.
        width_px: The band's radial width, in ring-plane pixels.
    """

    kind: Literal['gap'] = _kind('gap')
    width_px: Positive = required(
        'idealized',
        ring_key_sentence(_FEATURES, 'width_px'),
        editor=EditorHint(minimum=0.1, maximum=10000.0, decimals=1),
    )


@dataclass(frozen=True, kw_only=True)
class IdealizedRingFeatureEdge(IdealizedRingFeature):
    """A one-sided edge: ``tau`` on one side of the orbit.

    Parameters:
        kind: ``edge``.
        side: The side of the orbit the edge fills.
    """

    kind: Literal['edge'] = _kind('edge')
    side: RingSide | None = optional(
        'idealized',
        'The side of the orbit the edge fills: ``in`` is a sheet bounded by its outer '
        'edge, and ``out`` a sheet bounded by its inner edge.',
        default=RING_SIDE_DEFAULTS['edge'],
    )


@dataclass(frozen=True, kw_only=True)
class IdealizedRingFeatureRamp(IdealizedRingFeature):
    """A ramp: a linear rise in ``tau`` across a band from the orbit outward.

    Parameters:
        kind: ``ramp``.
        width_px: The band's radial width, in ring-plane pixels.
        side: The end of the band that carries ``tau``.
    """

    kind: Literal['ramp'] = _kind('ramp')
    width_px: Positive = required(
        'idealized',
        ring_key_sentence(_FEATURES, 'width_px'),
        editor=EditorHint(minimum=0.1, maximum=10000.0, decimals=1),
    )
    side: RingSide | None = optional(
        'idealized',
        'The end of the band that carries ``tau``: ``out`` rises from 0 at the orbit to '
        '``tau`` at the outer end, and ``in`` mirrors it.',
        default=RING_SIDE_DEFAULTS['ramp'],
    )

    def effective_side(self) -> RingSide:
        """The end of the band that carries ``tau``, with the declared default when unset.

        Returns:
            ``side``, or the ramp's default side.
        """
        return cast(RingSide, RING_SIDE_DEFAULTS['ramp']) if self.side is None else self.side


@dataclass(frozen=True, kw_only=True)
class IdealizedRingFeatureWave(IdealizedRingFeature):
    """A density-wave train: a damped radial sinusoid in ``tau``, launched at the orbit.

    Parameters:
        kind: ``wave``.
        wavelength_px: The train's radial wavelength, in ring-plane pixels.
        density_wave_damping_px: The train's radial e-folding length, in ring-plane
            pixels.
    """

    kind: Literal['wave'] = _kind('wave')
    wavelength_px: Positive = required(
        'idealized',
        ring_key_sentence(_FEATURES, 'wavelength_px'),
        editor=EditorHint(minimum=0.1, maximum=10000.0, decimals=1),
    )
    density_wave_damping_px: Positive = required(
        'idealized',
        ring_key_sentence(_FEATURES, 'density_wave_damping_px'),
        editor=EditorHint(minimum=0.1, maximum=10000.0, decimals=1),
    )


#: One ``ring_system.features`` entry as the navigator may read it, picked by its kind.
IdealizedRingFeatureEntry = Annotated[
    IdealizedRingFeatureRinglet
    | IdealizedRingFeatureGap
    | IdealizedRingFeatureEdge
    | IdealizedRingFeatureRamp
    | IdealizedRingFeatureWave,
    tagged('kind'),
]

#: Each kind's member of :data:`IdealizedRingFeatureEntry`.
_KIND_MEMBERS: tuple[type[IdealizedRingFeature], ...] = get_args(
    get_args(IdealizedRingFeatureEntry)[0]
)


def _shape_keys(member: type[IdealizedRingFeature]) -> dict[str, str]:
    """The radial shape keys one kind's member adds: ``'required'`` or ``'optional'``."""
    common = {item.name for item in dataclasses.fields(IdealizedRingFeature)}
    return {
        item.name: 'required' if declaration_of(item).required else 'optional'
        for item in dataclasses.fields(member)
        if item.name not in common
    }


def _member_kind(member: type[IdealizedRingFeature]) -> str:
    """The kind that picks one member of :data:`IdealizedRingFeatureEntry`."""
    kind: str = get_args(get_type_hints(member)['kind'])[0]
    return kind


#: The radial shape keys each feature kind takes, each ``'required'`` or ``'optional'``,
#: read from the kind's member of :data:`IdealizedRingFeatureEntry`.  A key a kind does
#: not list is an unknown key of that kind.
RING_KIND_SHAPE_KEYS: dict[str, dict[str, str]] = {
    _member_kind(member): _shape_keys(member) for member in _KIND_MEMBERS
}

#: Every radial shape key, in the order the kinds first take them.
RING_SHAPE_KEYS: tuple[str, ...] = tuple(
    dict.fromkeys(key for keys in RING_KIND_SHAPE_KEYS.values() for key in keys)
)


@dataclass(frozen=True, kw_only=True)
class IdealizedRingSystem:
    """The keys of the ``ring_system`` block that a real pipeline could know.

    These are the shared projection geometry, the system's range and pixel scale, which
    SPICE gives, the phase angle, and the catalog features.

    Parameters:
        geometry: The ring plane's projection onto the frame.
        features: The radial optical-depth features.
        range_km: The ring system's distance from the observer, in km.
        km_per_pixel: The ring plane's scale, in km per ring-plane pixel.
        phase_deg: The phase angle the photometry is evaluated at, in degrees.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    geometry: RingSystemGeometry = required(
        'idealized',
        "The ring plane's projection onto the frame, which the renderer and the navigator "
        'both project through.',
    )
    features: tuple[IdealizedRingFeatureEntry, ...] | None = optional(
        'idealized',
        'The radial optical-depth features, each a mapping picked by its ``kind``.',
        when_absent='no features',
    )
    range_km: Positive | None = optional(
        'idealized',
        "The ring system's distance from the observer, in km, which orders it against the "
        "bodies. A scene's ``spk_error`` moves the system in inverse proportion to it.",
        when_absent='no depth: the system may not overlap a body',
        editor=EditorHint(minimum=0.01, maximum=1.0e12, decimals=1),
    )
    km_per_pixel: Positive | None = optional(
        'idealized',
        "The ring plane's scale, in km per ring-plane pixel, which turns the plane's "
        'line-of-sight depth into km.',
        default=DEFAULT_RING_KM_PER_PIXEL,
        editor=EditorHint(minimum=0.001, maximum=1.0e9, decimals=3),
        label='Scale (km/px)',
    )
    phase_deg: PhaseAngle | None = optional(
        'idealized',
        'The phase angle the ring photometry is evaluated at, in degrees.',
        default=0.0,
        editor=EditorHint(minimum=0.0, maximum=180.0, decimals=1),
    )
