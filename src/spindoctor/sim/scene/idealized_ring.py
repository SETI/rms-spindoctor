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
import math
from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING, Annotated, Any, Literal, cast, get_args, get_type_hints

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

if TYPE_CHECKING:  # pragma: no cover - typing-only import
    from _typeshed import DataclassInstance

__all__ = [
    'DEFAULT_RING_KM_PER_PIXEL',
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
    'RingProjectionKind',
    'RingSide',
    'RingSystemGeometry',
]

#: The radial profile a ring feature draws.
RingFeatureKind = Literal['ringlet', 'gap', 'edge', 'ramp', 'wave', 'envelope']
#: Every ring feature kind.
RING_FEATURE_KINDS: tuple[str, ...] = get_args(RingFeatureKind)
#: The side of its orbit a one-sided feature fills.
RingSide = Literal['in', 'out']
#: How the ring plane projects onto the frame.
RingProjectionKind = Literal['orthographic', 'perspective']

#: The km per ring-plane pixel of a ring system that leaves ``km_per_pixel`` out.
DEFAULT_RING_KM_PER_PIXEL = 1.0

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
        projection: How the ring plane projects onto the frame.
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
    projection: RingProjectionKind | None = optional(
        'idealized',
        'How the ring plane projects onto the frame: ``orthographic`` draws every line '
        'of sight parallel, as from a camera infinitely far away, and ``perspective`` '
        "draws the view of a pinhole camera at the system's ``range_km``, its optical "
        'axis through the frame center. A perspective system sets ``range_km`` and '
        '``km_per_pixel``.',
        default='orthographic',
        label='Projection',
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


_BAND_WIDTH_RULE = 'A band sets exactly one of ``width_px``, ``width_km``, and ``outer_orbit``.'
_BAND_WIDTH_ABSENT = (
    'another of ``width_px``, ``width_km``, and ``outer_orbit`` gives the outer edge'
)
_RAMP_WIDTH_RULE = 'A ramp sets exactly one of ``width_px`` and ``width_km``.'


def _check_band_outer(feature: Any, outer_orbit: RingFeatureOrbit | None) -> None:
    """Refuse a band whose outer edge is given twice or not at all, or lies inside.

    Parameters:
        feature: A ringlet, gap, or ramp.
        outer_orbit: The band's outer orbit, or None for a kind that takes none.

    Raises:
        RuleError: If not exactly one of the width keys and the outer orbit is set, or
            the outer orbit's semimajor axis is not larger than the orbit's, in the
            same unit.
    """
    given = [
        key
        for key, value in (
            ('width_px', feature.width_px),
            ('width_km', feature.width_km),
            ('outer_orbit', outer_orbit),
        )
        if value is not None
    ]
    if len(given) != 1:
        choices = (
            'width_px, width_km, and outer_orbit'
            if hasattr(feature, 'outer_orbit')
            else ('width_px and width_km')
        )
        raise RuleError(
            f'sets exactly one of {choices}, which place the outer edge; this feature sets '
            f'{len(given)}',
            at=(),
            reads=tuple(given) or ('width_px',),
        )
    if outer_orbit is None:
        return
    orbit = feature.orbit
    if outer_orbit.unit != orbit.unit or outer_orbit.a <= orbit.a:
        raise RuleError(
            f"needs a semimajor axis larger than the orbit's a_{orbit.unit} = {orbit.a!r}, "
            f'in the same unit; got a_{outer_orbit.unit} = {outer_orbit.a!r}',
            at=('outer_orbit', f'a_{outer_orbit.unit}'),
            reads=(('orbit', f'a_{orbit.unit}'), ('outer_orbit', f'a_{outer_orbit.unit}')),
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
        width_px: The band's radial width, in ring-plane pixels.
    """

    kind: Literal['ringlet'] = _kind('ringlet')
    width_px: Positive | None = optional(
        'idealized',
        ring_key_sentence(_FEATURES, 'width_px', more=_BAND_WIDTH_RULE),
        when_absent=_BAND_WIDTH_ABSENT,
        editor=EditorHint(minimum=0.1, maximum=10000.0, decimals=1),
    )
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
        width_px: The band's radial width, in ring-plane pixels.
    """

    kind: Literal['gap'] = _kind('gap')
    width_px: Positive | None = optional(
        'idealized',
        ring_key_sentence(_FEATURES, 'width_px', more=_BAND_WIDTH_RULE),
        when_absent=_BAND_WIDTH_ABSENT,
        editor=EditorHint(minimum=0.1, maximum=10000.0, decimals=1),
    )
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
        width_px: The band's radial width, in ring-plane pixels.
        side: The end of the band that carries ``tau``.
    """

    kind: Literal['ramp'] = _kind('ramp')
    width_px: Positive | None = optional(
        'idealized',
        ring_key_sentence(_FEATURES, 'width_px', more=_RAMP_WIDTH_RULE),
        when_absent='``width_km`` gives the width',
        editor=EditorHint(minimum=0.1, maximum=10000.0, decimals=1),
    )
    width_km: Positive | None = optional(
        'idealized',
        ring_key_sentence(_FEATURES, 'width_km', more=_RAMP_WIDTH_RULE),
        when_absent='``width_px`` gives the width',
        editor=EditorHint(minimum=0.001, maximum=1.0e5, decimals=3),
    )
    side: RingSide | None = optional(
        'idealized',
        'The end of the band that carries ``tau``: ``out`` rises from 0 at the orbit to '
        '``tau`` at the outer end, and ``in`` mirrors it.',
        default=RING_SIDE_DEFAULTS['ramp'],
    )

    def __post_init__(self) -> None:
        """Refuse a ramp whose width is given twice, or not at all."""
        super().__post_init__()
        _check_band_outer(self, None)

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


_ENVELOPE_PROFILE = 'ring_system.features.profile'
_ENVELOPE_OFFSET_RULE = 'A sample sets exactly one of ``offset_px`` and ``offset_km``.'
_ENVELOPE_SHAPE_RULE = 'An envelope sets exactly one of ``fwhm_px``, ``fwhm_km``, and ``profile``.'


@dataclass(frozen=True, kw_only=True)
class RingEnvelopePoint:
    """One sample of a tabulated envelope: its relative optical depth at a radial offset.

    A sample gives its offset in ring-plane pixels or in km, and sets exactly one of the two.

    Parameters:
        offset_px: The sample's radius, in ring-plane pixels outward of the orbit.
        offset_km: The sample's radius, in km outward of the orbit.
        level: The sample's relative optical depth.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    offset_px: Float | None = optional(
        'idealized',
        ring_key_sentence(_ENVELOPE_PROFILE, 'offset_px', more=_ENVELOPE_OFFSET_RULE),
        when_absent='``offset_km`` gives the offset',
        editor=EditorHint(minimum=-1.0e5, maximum=1.0e5, decimals=2),
        label='Offset from orbit (px)',
    )
    offset_km: Float | None = optional(
        'idealized',
        ring_key_sentence(_ENVELOPE_PROFILE, 'offset_km', more=_ENVELOPE_OFFSET_RULE),
        when_absent='``offset_px`` gives the offset',
        editor=EditorHint(minimum=-1.0e9, maximum=1.0e9, decimals=3),
        label='Offset from orbit (km)',
    )
    level: NonNeg = required(
        'idealized',
        ring_key_sentence(_ENVELOPE_PROFILE, 'level'),
        editor=EditorHint(minimum=0.0, maximum=1.0e6, decimals=4),
    )

    def __post_init__(self) -> None:
        """Refuse a sample that gives its offset twice or not at all."""
        if (self.offset_px is None) == (self.offset_km is None):
            raise RuleError(
                'sets exactly one of offset_px and offset_km',
                at=(),
                reads=('offset_px', 'offset_km'),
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
        fwhm_px: A Gaussian envelope's full width at half maximum, in ring-plane pixels.
        fwhm_km: A Gaussian envelope's full width at half maximum, in km.
        profile: A tabulated envelope's samples, in order of increasing offset.
    """

    kind: Literal['envelope'] = _kind('envelope')
    fwhm_px: Positive | None = optional(
        'idealized',
        ring_key_sentence(_FEATURES, 'fwhm_px', more=_ENVELOPE_SHAPE_RULE),
        when_absent='``fwhm_km`` or ``profile`` gives the shape',
        editor=EditorHint(minimum=0.1, maximum=1.0e5, decimals=1),
    )
    fwhm_km: Positive | None = optional(
        'idealized',
        ring_key_sentence(_FEATURES, 'fwhm_km', more=_ENVELOPE_SHAPE_RULE),
        when_absent='``fwhm_px`` or ``profile`` gives the shape',
        editor=EditorHint(minimum=0.001, maximum=1.0e9, decimals=3),
    )
    profile: tuple[RingEnvelopePoint, ...] | None = optional(
        'idealized',
        ring_key_sentence(
            _FEATURES,
            'profile',
            more=(
                f'{_ENVELOPE_SHAPE_RULE} The offsets increase from one sample to the next, '
                'the offsets are all in pixels or all in km, and the levels are scaled so that the '
                'largest is ``tau``. The profile is '
                'zero outside the listed offsets, so a table that ends above zero ends in a '
                'sharp edge.'
            ),
        ),
        when_absent='``fwhm_px`` or ``fwhm_km`` gives the shape',
    )

    def __post_init__(self) -> None:
        """Refuse an envelope whose shape is given twice or not at all, or a bad table."""
        super().__post_init__()
        given = [
            key
            for key, value in (
                ('fwhm_px', self.fwhm_px),
                ('fwhm_km', self.fwhm_km),
                ('profile', self.profile),
            )
            if value is not None
        ]
        if len(given) != 1:
            raise RuleError(
                'sets exactly one of fwhm_px, fwhm_km, and profile, which give the shape; '
                f'this feature sets {len(given)}',
                at=(),
                reads=tuple(given) or ('fwhm_px',),
            )
        if self.profile is None:
            return
        if len(self.profile) < 2:
            raise RuleError(
                f'needs at least 2 samples; got {len(self.profile)}',
                at=('profile',),
                reads=('profile',),
            )
        if len({point.offset_px is None for point in self.profile}) != 1:
            raise RuleError(
                'needs every sample to give its offset the same way, all in offset_px or '
                'all in offset_km',
                at=('profile',),
                reads=('profile',),
            )
        offsets = [
            cast(float, point.offset_px if point.offset_px is not None else point.offset_km)
            for point in self.profile
        ]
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

    These are the shared projection geometry, the system's range and pixel scale, which
    SPICE gives, the planet the rings circle, and the catalog features.  The scene's
    ``sun`` lights the rings.

    Parameters:
        geometry: The ring plane's projection onto the frame.
        features: The radial optical-depth features.
        range_km: The ring system's distance from the observer, in km.
        km_per_pixel: The ring plane's scale, in km per ring-plane pixel.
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
        'line-of-sight depth into km and places every ring-plane length given in km. A '
        'system with a length in km sets it.',
        default=DEFAULT_RING_KM_PER_PIXEL,
        editor=EditorHint(minimum=0.001, maximum=1.0e9, decimals=3),
        label='Scale (km/px)',
    )
    planet: Str | None = optional(
        'idealized',
        'The name of the body the rings circle. The planet casts its shadow on the '
        "rings, and the rings cast theirs on the planet, both from the scene's ``sun``. "
        'The planet is an ellipsoid body centered on the ring system at its range, with '
        'its equator in the ring plane and equal semi-axes ``semi_b_px`` and '
        '``semi_c_px``.',
        when_absent='no planet: the rings cast no shadow, and receive none',
    )

    def __post_init__(self) -> None:
        """Refuse a length in km or a perspective view in a system without a scale or range.

        A length in km is placed through ``km_per_pixel``, so a system that gives one sets
        the scale rather than taking its default, and sets ``range_km``, which places a
        system seen from a stated distance.  A perspective view is seen from
        ``range_km``, and its focal length in pixels is ``range_km / km_per_pixel``, so
        it sets both too, with a finite quotient.

        Raises:
            RuleError: If a feature sets a ``_km`` key, or the geometry sets a perspective
                projection, and the system leaves ``km_per_pixel`` or ``range_km`` out,
                or if a perspective system's focal length in pixels is infinite or zero.
        """
        missing = [key for key in ('km_per_pixel', 'range_km') if getattr(self, key) is None]
        if not missing:
            if self.geometry.projection == 'perspective':
                assert self.range_km is not None
                assert self.km_per_pixel is not None
                focal = float(self.range_km) / float(self.km_per_pixel)
                if not (math.isfinite(focal) and focal > 0.0):
                    raise RuleError(
                        'sets range_km / km_per_pixel, the perspective focal length in '
                        f'pixels, to a finite, positive value, not {focal}',
                        at=('km_per_pixel',),
                        reads=('range_km', 'km_per_pixel'),
                    )
            return
        if self.geometry.projection == 'perspective':
            raise RuleError(
                f'sets {" and ".join(missing)}, because its geometry sets a perspective projection',
                at=(missing[0],),
                reads=(missing[0], ('geometry', 'projection')),
            )
        for index, feature in enumerate(self.features or ()):
            at = _first_km_key(feature)
            if at is not None:
                raise RuleError(
                    f'sets {" and ".join(missing)}, because feature {index} gives a length in '
                    f'km ({".".join(map(str, at))})',
                    at=(missing[0],),
                    reads=(missing[0], ('features', index, *at)),
                )


def _first_km_key(block: object) -> tuple[str | int, ...] | None:
    """The path of the first ``_km`` key a typed ring block sets, at any depth.

    Parameters:
        block: A typed ring block.

    Returns:
        The key's path within the block, or None if the block sets no ``_km`` key.
    """
    for item in dataclasses.fields(cast('DataclassInstance', block)):
        value = getattr(block, item.name)
        if value is None:
            continue
        if item.name.endswith('_km'):
            return (item.name,)
        children = value if isinstance(value, tuple) else (value,)
        for index, child in enumerate(children):
            if dataclasses.is_dataclass(child) and not isinstance(child, type):
                inner = _first_km_key(child)
                if inner is not None:
                    prefix = (item.name, index) if isinstance(value, tuple) else (item.name,)
                    return (*prefix, *inner)
    return None
