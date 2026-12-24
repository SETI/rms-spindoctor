"""The idealized types of a scene's ``ring_system`` block, which a real pipeline knows.

:class:`IdealizedRingSystem` holds the ring system's shared projection geometry, its
range and pixel scale, its phase angle, and its list of radial optical-depth features.
Each feature is one member of a tagged union on its ``kind``
(:data:`IdealizedRingFeatureEntry`): every member takes the keys of
:class:`IdealizedRingFeature`, its catalog orbit
(:mod:`spindoctor.sim.scene.idealized_ring_orbit`) and optical depth, and adds the radial
shape keys its kind draws.  A shape key on a kind that does not draw it is an unknown
key of that kind.  The truth-bearing types
(:mod:`spindoctor.sim.scene.truth_ring`) extend these with the photometry, the planted
orbit error, and the clutter the navigator is never told about.

:data:`RING_KIND_SHAPE_KEYS` and :data:`RING_SHAPE_KEYS` are read from the members, so
the scene editor's kind switch follows the types.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from itertools import pairwise
from typing import Annotated, Any, Literal, cast, get_args, get_type_hints

from pydantic import AfterValidator

from spindoctor.schema import (
    SCHEMA_CONFIG,
    Bool,
    Float,
    NonNeg,
    Positive,
    RuleError,
    Str,
    tagged,
)
from spindoctor.sim.scene.declare import (
    EditorHint,
    FloatWithin,
    declaration_of,
    optional,
    required,
)
from spindoctor.sim.scene.fields import (
    RING_SIDE_DEFAULTS,
    default_ring_feature_name,
    ring_key_sentence,
)
from spindoctor.sim.scene.idealized_ring_orbit import RingFeatureOrbit, RingFeatureOrbitSigma

__all__ = [
    'RING_FEATURE_KINDS',
    'RING_KIND_SHAPE_KEYS',
    'RING_SHAPE_KEYS',
    'IdealizedRingFeature',
    'IdealizedRingFeatureEdge',
    'IdealizedRingFeatureEntry',
    'IdealizedRingFeatureEnvelope',
    'IdealizedRingFeatureGap',
    'IdealizedRingFeatureRamp',
    'IdealizedRingFeatureRinglet',
    'IdealizedRingFeatureWave',
    'IdealizedRingSystem',
    'OpeningAngle',
    'PhaseAngle',
    'RingEnvelopePoint',
    'RingFeatureKind',
    'RingSide',
    'RingSystemGeometry',
]

#: The radial profile a ring feature draws.
RingFeatureKind = Literal['ringlet', 'gap', 'edge', 'ramp', 'wave', 'envelope']
#: Every ring feature kind.
RING_FEATURE_KINDS: tuple[str, ...] = get_args(RingFeatureKind)
#: The side of its orbit a one-sided feature fills.
RingSide = Literal['in', 'out']

#: A ring-plane opening angle, in degrees: 0 is edge-on, and 90 is face-on.
OpeningAngle = Annotated[Float, AfterValidator(FloatWithin(-90.0, 90.0, low_open=True))]
#: A phase angle, in degrees.
PhaseAngle = Annotated[Float, AfterValidator(FloatWithin(0.0, 180.0))]

_FEATURES = 'ring_system.features'


@dataclass(frozen=True, kw_only=True)
class RingSystemGeometry:
    """The ring plane's projection onto the frame, which both sides project through.

    Parameters:
        center_v: The ring system center's v, in pixels.
        center_u: The ring system center's u, in pixels.
        opening_deg_obs: The ring plane's opening angle toward the observer, in degrees.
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
        'Zero is edge-on: the rings draw a line of their vertical thickness, and the navigator '
        'predicts nothing. It has no default, since 90 would draw sky-plane circles.',
        editor=EditorHint(minimum=-89.9, maximum=90.0, decimals=1),
        label='Opening angle to observer (deg)',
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


_BAND_WIDTH_RULE = 'A band sets exactly one of ``width_km`` and ``outer_orbit``.'
_BAND_WIDTH_ABSENT = '``outer_orbit`` gives the outer edge'


def _check_band_outer(feature: Any, outer_orbit: RingFeatureOrbit | None) -> None:
    """Refuse a band whose outer edge is given twice or not at all, or lies inside.

    Parameters:
        feature: A ringlet, gap, or ramp.
        outer_orbit: The band's outer orbit, or None for a kind that takes none.

    Raises:
        RuleError: If not exactly one of the width key and the outer orbit is set, or
            the outer orbit's semimajor axis is not larger than the orbit's.
    """
    given = [
        key
        for key, value in (('width_km', feature.width_km), ('outer_orbit', outer_orbit))
        if value is not None
    ]
    if len(given) != 1:
        choices = 'width_km and outer_orbit' if hasattr(feature, 'outer_orbit') else 'width_km'
        raise RuleError(
            f'sets exactly one of {choices}, which place the outer edge; this feature sets '
            f'{len(given)}',
            at=(),
            reads=tuple(given) or ('width_km',),
        )
    if outer_orbit is None:
        return
    orbit = feature.orbit
    if outer_orbit.a <= orbit.a:
        raise RuleError(
            f"needs a semimajor axis larger than the orbit's a_km = {orbit.a!r}; got "
            f'a_km = {outer_orbit.a!r}',
            at=('outer_orbit', 'a_km'),
            reads=(('orbit', 'a_km'), ('outer_orbit', 'a_km')),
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

    def __post_init__(self) -> None:
        """Check the keys that every feature takes; each kind's member adds its own checks.

        Raises:
            RuleError: If the feature is an edge or a wave, which have no outer edge, and
                declares an uncertainty for one.
        """
        sigma = self.declared_orbit_sigma
        if sigma is not None and sigma.outer_orbit is not None and not self.has_outer_edge():
            raise RuleError(
                f'declares an uncertainty for an outer edge, which this {self.kind} does not have',
                at=('declared_orbit_sigma', 'outer_orbit'),
                reads=(('declared_orbit_sigma', 'outer_orbit'), ('kind',)),
            )

    def has_outer_edge(self) -> bool:
        """Whether the feature has an outer edge for the navigator to predict.

        Returns:
            False for an edge and a wave, which are one edge; a ramp overrides it.
        """
        return self.kind not in ('edge', 'wave')

    def name_at(self, index: int) -> str:
        """The feature's name, or the name an unnamed feature takes from its position.

        Parameters:
            index: The entry's zero-based position in the ``features`` list.

        Returns:
            ``name``, or ``RING-FEATURE-<index + 1>`` when the entry leaves it out.
        """
        return default_ring_feature_name(index) if self.name is None else self.name


@dataclass(frozen=True, kw_only=True)
class IdealizedRingFeatureRinglet(IdealizedRingFeature):
    """A ringlet: ``tau`` across a band from the orbit outward.

    Parameters:
        kind: ``ringlet``.
        width_km: The band's radial width, in km.
    """

    kind: Literal['ringlet'] = _kind('ringlet')
    width_km: Positive | None = optional(
        'idealized',
        ring_key_sentence(_FEATURES, 'width_km', more=_BAND_WIDTH_RULE),
        when_absent=_BAND_WIDTH_ABSENT,
        editor=EditorHint(minimum=0.001, maximum=1.0e5, decimals=3),
    )
    outer_orbit: RingFeatureOrbit | None = optional(
        'idealized',
        "The outer edge's own catalog orbit, set in place of a width when the two edges "
        "have independent orbits. Its semimajor axis is larger than the orbit's, in the "
        'same unit.',
        when_absent='the outer edge is the orbit widened by the width',
    )

    def __post_init__(self) -> None:
        """Refuse a band whose outer edge is given twice, or not at all."""
        super().__post_init__()
        _check_band_outer(self, self.outer_orbit)


@dataclass(frozen=True, kw_only=True)
class IdealizedRingFeatureGap(IdealizedRingFeature):
    """A gap: ``tau`` taken away across a band from the orbit outward.

    Parameters:
        kind: ``gap``.
        width_km: The band's radial width, in km.
    """

    kind: Literal['gap'] = _kind('gap')
    width_km: Positive | None = optional(
        'idealized',
        ring_key_sentence(_FEATURES, 'width_km', more=_BAND_WIDTH_RULE),
        when_absent=_BAND_WIDTH_ABSENT,
        editor=EditorHint(minimum=0.001, maximum=1.0e5, decimals=3),
    )
    outer_orbit: RingFeatureOrbit | None = optional(
        'idealized',
        "The outer edge's own catalog orbit, set in place of a width when the two edges "
        "have independent orbits. Its semimajor axis is larger than the orbit's, in the "
        'same unit.',
        when_absent='the outer edge is the orbit widened by the width',
    )

    def __post_init__(self) -> None:
        """Refuse a band whose outer edge is given twice, or not at all."""
        super().__post_init__()
        _check_band_outer(self, self.outer_orbit)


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
        width_km: The band's radial width, in km.
        side: The end of the band that carries ``tau``.
    """

    kind: Literal['ramp'] = _kind('ramp')
    width_km: Positive = required(
        'idealized',
        ring_key_sentence(_FEATURES, 'width_km'),
        editor=EditorHint(minimum=0.001, maximum=1.0e5, decimals=3),
    )
    side: RingSide | None = optional(
        'idealized',
        'The end of the band that carries ``tau``: ``out`` rises from 0 at the orbit to '
        '``tau`` at the outer end, and ``in`` mirrors it.',
        default=RING_SIDE_DEFAULTS['ramp'],
    )

    def has_outer_edge(self) -> bool:
        """Whether the ramp has an outer edge: only a ramp that rises outward does.

        Returns:
            True when the ramp's side is ``out``.
        """
        return self.effective_side() == 'out'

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
        wavelength_km: The train's radial wavelength, in km.
        density_wave_damping_km: The train's radial e-folding length, in km.
    """

    kind: Literal['wave'] = _kind('wave')
    wavelength_km: Positive = required(
        'idealized',
        ring_key_sentence(_FEATURES, 'wavelength_km'),
        editor=EditorHint(minimum=0.001, maximum=1.0e5, decimals=3),
    )
    density_wave_damping_km: Positive = required(
        'idealized',
        ring_key_sentence(_FEATURES, 'density_wave_damping_km'),
        editor=EditorHint(minimum=0.001, maximum=1.0e5, decimals=3),
    )


_ENVELOPE_PROFILE = 'ring_system.features.profile'
_ENVELOPE_SHAPE_RULE = 'An envelope sets exactly one of ``fwhm_km`` and ``profile``.'


@dataclass(frozen=True, kw_only=True)
class RingEnvelopePoint:
    """One sample of a tabulated envelope: its relative optical depth at a radial offset.

    Parameters:
        offset_km: The sample's radius, in km outward of the orbit.
        level: The sample's relative optical depth.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    offset_km: Float = required(
        'idealized',
        ring_key_sentence(_ENVELOPE_PROFILE, 'offset_km'),
        editor=EditorHint(minimum=-1.0e9, maximum=1.0e9, decimals=3),
        label='Offset from orbit (km)',
    )
    level: NonNeg = required(
        'idealized',
        ring_key_sentence(_ENVELOPE_PROFILE, 'level'),
        editor=EditorHint(minimum=0.0, maximum=1.0e6, decimals=4),
    )


@dataclass(frozen=True, kw_only=True)
class IdealizedRingFeatureEnvelope(IdealizedRingFeature):
    """A smooth radial envelope: a Gaussian or a tabulated profile of ``tau``.

    The orbit is the envelope's center line, and ``tau`` is its peak optical depth.  A
    Gaussian envelope sets its full width at half maximum; a tabulated one lists samples
    of its shape.  An envelope exposes no boundary to the navigator, even
    when a table's sharp cutoff makes an edge in the rendered image.

    Parameters:
        kind: ``envelope``.
        fwhm_km: A Gaussian envelope's full width at half maximum, in km.
        profile: A tabulated envelope's samples, in order of increasing offset.
    """

    kind: Literal['envelope'] = _kind('envelope')
    fwhm_km: Positive | None = optional(
        'idealized',
        ring_key_sentence(_FEATURES, 'fwhm_km', more=_ENVELOPE_SHAPE_RULE),
        when_absent='``profile`` gives the shape',
        editor=EditorHint(minimum=0.001, maximum=1.0e9, decimals=3),
    )
    profile: tuple[RingEnvelopePoint, ...] | None = optional(
        'idealized',
        ring_key_sentence(
            _FEATURES,
            'profile',
            more=(
                f'{_ENVELOPE_SHAPE_RULE} The offsets increase from one sample to the next, '
                'and the levels are scaled so that the largest is ``tau``. The profile is '
                'zero outside the listed offsets, so a table that ends above zero ends in a '
                'sharp edge.'
            ),
        ),
        when_absent='``fwhm_km`` gives the shape',
    )

    def __post_init__(self) -> None:
        """Refuse an envelope whose shape is given twice or not at all, or a bad table."""
        super().__post_init__()
        given = [
            key
            for key, value in (('fwhm_km', self.fwhm_km), ('profile', self.profile))
            if value is not None
        ]
        if len(given) != 1:
            raise RuleError(
                'sets exactly one of fwhm_km and profile, which give the shape; '
                f'this feature sets {len(given)}',
                at=(),
                reads=tuple(given) or ('fwhm_km',),
            )
        if self.profile is None:
            return
        if len(self.profile) < 2:
            raise RuleError(
                f'needs at least 2 samples; got {len(self.profile)}',
                at=('profile',),
                reads=('profile',),
            )
        offsets = [point.offset_km for point in self.profile]
        if any(later <= earlier for earlier, later in pairwise(offsets)):
            raise RuleError(
                f'needs offsets that increase from one sample to the next; got {offsets!r}',
                at=('profile',),
                reads=('profile',),
            )
        if max(point.level for point in self.profile) <= 0.0:
            raise RuleError(
                'needs at least one sample with a level above 0',
                at=('profile',),
                reads=('profile',),
            )


#: One ``ring_system.features`` entry as the navigator may read it, picked by its kind.
IdealizedRingFeatureEntry = Annotated[
    IdealizedRingFeatureRinglet
    | IdealizedRingFeatureGap
    | IdealizedRingFeatureEdge
    | IdealizedRingFeatureRamp
    | IdealizedRingFeatureWave
    | IdealizedRingFeatureEnvelope,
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

    These are the shared projection geometry, the system's range, which
    SPICE gives, the planet the rings circle, and the catalog features.  The scene's
    ``sun`` lights the rings.

    Parameters:
        geometry: The ring plane's projection onto the frame.
        features: The radial optical-depth features.
        range_km: The ring system's distance from the observer, in km.
        planet: The name of the body the rings circle.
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
    range_km: Positive = required(
        'idealized',
        "The ring system's distance from the observer, in km, which is also the range of "
        'its planet. The system is drawn as a pinhole camera at that range sees it, under the '
        "scene's ``camera_projection`` setting. The range times the frame's angular pixel "
        "scale is the ring plane's km per ring-plane pixel. "
        "A scene's ``spk_error`` moves the system in inverse proportion to the range.",
        editor=EditorHint(minimum=0.01, maximum=1.0e12, decimals=1),
    )
    planet: Str | None = optional(
        'idealized',
        'The name of the body the rings circle. The planet casts its shadow on the '
        "rings, and the rings cast theirs on the planet, both from the scene's ``sun``. "
        'The planet is an ellipsoid body centered on the ring system at its range, with '
        'its equator in the ring plane and equal semi-axes ``semi_b_px`` and '
        '``semi_c_px``.',
        when_absent='the scene is refused: every ring system states its planet',
    )
