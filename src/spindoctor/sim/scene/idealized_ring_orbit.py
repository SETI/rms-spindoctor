"""The idealized types of a ring feature's orbit, which a real pipeline knows.

:class:`RingFeatureOrbit` is a feature's catalog orbit: its semimajor axis and
eccentric amplitude, in km, its pericenter and precession rate,
and the radial modes (:class:`RingFeatureOrbitMode`), inclination modes
(:class:`RingFeatureInclinationMode`), and edge wave (:class:`RingFeatureEdgeWave`)
that perturb the edge.  :class:`RingFeatureOrbitSigma` is the 1-sigma uncertainty a
feature declares for its orbit.  The feature and ring-system types that hold these
blocks are in :mod:`spindoctor.sim.scene.idealized_ring`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Annotated

from pydantic import AfterValidator

from spindoctor.schema import SCHEMA_CONFIG, Float, Int, NonNeg, Positive, RuleError
from spindoctor.sim.scene.declare import EditorHint, FloatWithin, IntWithin, optional, required
from spindoctor.sim.scene.fields import ring_key_sentence

__all__ = [
    'RING_EDGE_WAVE_DAMPING_MAX_DEG',
    'EdgeWaveDamping',
    'InclinationWavenumber',
    'ModeWavenumber',
    'RingEdgeSigma',
    'RingFeatureEdgeWave',
    'RingFeatureInclinationMode',
    'RingFeatureOrbit',
    'RingFeatureOrbitMode',
    'RingFeatureOrbitSigma',
]

# The edge-wave longitude difference is taken modulo 2*pi, so just upstream of the
# launch longitude the wave carries a wrap-seam residual of amp_km * exp(-2*pi/damping)
# with the damping in radians.  Capping the damping at 2 radians, 360/pi degrees (about
# 114.59), bounds that residual at exp(-pi), about 4.3% of amp_km, keeping the seam
# visually negligible.
RING_EDGE_WAVE_DAMPING_MAX_DEG: float = 360.0 / math.pi

#: The azimuthal e-folding length of an edge wave, in degrees of downstream longitude.
EdgeWaveDamping = Annotated[
    Float, AfterValidator(FloatWithin(0.0, RING_EDGE_WAVE_DAMPING_MAX_DEG, low_open=True))
]
#: A radial mode's azimuthal wavenumber, from -90 to 90: 0 is a breathing mode.  A negative
#: wavenumber draws the same shape as its positive twin, as the catalog writes it; the
#: pattern speed alone sets the direction the pattern turns.
ModeWavenumber = Annotated[Int, AfterValidator(IntWithin(-90, 90))]
#: An inclination mode's azimuthal wavenumber, from 1 to 90: 1 tilts the edge as a whole.
InclinationWavenumber = Annotated[Int, AfterValidator(IntWithin(1, 90))]

_ORBIT = 'ring_system.features.orbit'
_MODES = 'ring_system.features.orbit.modes'
_INCLINATION_MODES = 'ring_system.features.orbit.inclination_modes'
_EDGE_WAVE = 'ring_system.features.orbit.edge_wave'


@dataclass(frozen=True, kw_only=True)
class RingFeatureOrbitMode:
    """One m-mode of a feature's orbit: an m-lobed radial distortion of its edge.

    Parameters:
        m: The mode's azimuthal wavenumber.
        amp_km: The mode's radial amplitude, in km.
        peri_deg: The longitude of one of the mode's pericenters at the ring epoch, in
            degrees.
        pattern_speed_deg_per_day: The rate at which the pericenter turns, in degrees per
            day.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    m: ModeWavenumber = required(
        'idealized',
        "The mode's azimuthal wavenumber, from -90 to 90. The edge's radius is the orbit's "
        'minus amp times cos(m (longitude - peri)), and for m = 0, minus amp times '
        'cos(peri): a breathing of the whole edge.',
        editor=EditorHint(minimum=-90, maximum=90),
        label='Wavenumber m',
    )
    amp_km: NonNeg | None = optional(
        'idealized',
        ring_key_sentence(_MODES, 'amp_km'),
        default=0.0,
        editor=EditorHint(minimum=0.0, maximum=1.0e4, decimals=2),
    )
    peri_deg: Float | None = optional(
        'idealized',
        ring_key_sentence(_MODES, 'peri_deg'),
        default=0.0,
        editor=EditorHint(minimum=-360.0, maximum=360.0, decimals=2),
    )
    pattern_speed_deg_per_day: Float | None = optional(
        'idealized',
        ring_key_sentence(
            _MODES,
            'pattern_speed_deg_per_day',
            more="The pericenter moves at this rate over the time from the scene's "
            '``ring_epoch`` to its ``time``.',
        ),
        default=0.0,
        editor=EditorHint(minimum=-1.0e4, maximum=1.0e4, decimals=5),
    )


@dataclass(frozen=True, kw_only=True)
class RingFeatureInclinationMode:
    """One inclination mode of a feature's orbit: an m-lobed vertical warp of its edge.

    The edge rises out of the ring plane by ``amp * sin(m * (longitude - node))``; at
    m = 1 the edge is tilted as a whole.  The orthographic projection shows a height as
    a shift across the line of nodes, so the drawn edge moves by the height times the
    cotangent of the opening angle.  The navigator's ring model leaves the warp out,
    as the production ring model does.

    Parameters:
        m: The mode's azimuthal wavenumber.
        amp_km: The mode's vertical amplitude, in km.
        node_deg: The longitude of one of the mode's ascending nodes at the ring epoch,
            in degrees.
        pattern_speed_deg_per_day: The rate at which the node turns, in degrees per day.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    m: InclinationWavenumber | None = optional(
        'idealized',
        "The mode's azimuthal wavenumber, from 1 to 90; 1 tilts the edge as a whole.",
        default=1,
        editor=EditorHint(minimum=1, maximum=90),
        label='Wavenumber m',
    )
    amp_km: NonNeg | None = optional(
        'idealized',
        ring_key_sentence(_INCLINATION_MODES, 'amp_km'),
        default=0.0,
        editor=EditorHint(minimum=0.0, maximum=1.0e4, decimals=2),
    )
    node_deg: Float | None = optional(
        'idealized',
        ring_key_sentence(_INCLINATION_MODES, 'node_deg'),
        default=0.0,
        editor=EditorHint(minimum=-360.0, maximum=360.0, decimals=2),
    )
    pattern_speed_deg_per_day: Float | None = optional(
        'idealized',
        ring_key_sentence(
            _INCLINATION_MODES,
            'pattern_speed_deg_per_day',
            more="The node moves at this rate over the time from the scene's "
            '``ring_epoch`` to its ``time``.',
        ),
        default=0.0,
        editor=EditorHint(minimum=-1.0e4, maximum=1.0e4, decimals=5),
    )


@dataclass(frozen=True, kw_only=True)
class RingFeatureEdgeWave:
    """A satellite-driven edge wave: an azimuthal wave on the edge, damped downstream.

    Parameters:
        amp_km: The wave's radial amplitude at its launch longitude, in km.
        wavelength_km: The wave's azimuthal wavelength, in km.
        edge_wave_damping_deg: The wave's azimuthal e-folding length, in degrees.
        lam0_deg: The wave's launch longitude, in degrees.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    amp_km: NonNeg | None = optional(
        'idealized',
        ring_key_sentence(_EDGE_WAVE, 'amp_km'),
        default=0.0,
    )
    wavelength_km: Positive = required(
        'idealized',
        ring_key_sentence(_EDGE_WAVE, 'wavelength_km'),
    )
    edge_wave_damping_deg: EdgeWaveDamping = required(
        'idealized',
        ring_key_sentence(
            _EDGE_WAVE,
            'edge_wave_damping_deg',
            more='It is at most 360/pi, about 114.59: the longitude wraps, and just upstream of '
            'the launch longitude the wave leaves a residual of amp_km times '
            'exp(-360/edge_wave_damping_deg), which the cap holds to exp(-pi), about 4.3% '
            'of amp_km.',
        ),
    )
    lam0_deg: Float | None = optional(
        'idealized',
        ring_key_sentence(_EDGE_WAVE, 'lam0_deg'),
        default=0.0,
    )


@dataclass(frozen=True, kw_only=True)
class RingFeatureOrbit:
    """A feature's catalog orbit: a precessing ellipse, its modes, and an edge wave.

    Every orbital angle is a ring-plane longitude measured from the ascending node.  Every
    radial length is in km.

    Parameters:
        a_km: The semimajor axis, in km.
        ae_km: The eccentricity times the semimajor axis, in km.
        long_peri_deg: The pericenter longitude, in degrees.
        rate_peri_deg_per_day: The pericenter precession rate, in degrees per day.
        modes: The orbit's radial modes.
        inclination_modes: The orbit's inclination modes.
        edge_wave: The orbit's edge wave.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    a_km: Positive = required(
        'idealized',
        ring_key_sentence(
            _ORBIT,
            'a_km',
            more='The ring system turns km into ring-plane pixels with its range times the '
            "frame's angular pixel scale.",
        ),
        editor=EditorHint(minimum=0.1, maximum=1.0e7, decimals=2),
        label='Semimajor axis (km)',
    )
    ae_km: NonNeg | None = optional(
        'idealized',
        ring_key_sentence(
            _ORBIT,
            'ae_km',
            more='It is less than ``a_km``, so the edge is a closed ellipse.',
        ),
        default=0.0,
        editor=EditorHint(minimum=0.0, maximum=1.0e5, decimals=3),
        label='Eccentric amplitude ae (km)',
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
        'The radial modes of the edge, each an m-lobed radial distortion whose pattern '
        'turns at its own speed.',
        when_absent='no modes',
    )
    inclination_modes: tuple[RingFeatureInclinationMode, ...] | None = optional(
        'idealized',
        'The inclination modes of the edge, each an m-lobed vertical warp. They are drawn '
        "in the frame and left out of the navigator's prediction.",
        when_absent='no inclination modes',
    )
    edge_wave: RingFeatureEdgeWave | None = optional(
        'idealized',
        'A satellite-driven wave on the edge, damped downstream of its launch longitude.',
        when_absent='no edge wave',
    )

    @property
    def a(self) -> float:
        """The semimajor axis, in km."""
        return float(self.a_km)

    @property
    def ae(self) -> float:
        """The eccentricity times the semimajor axis, in km; 0 when unset."""
        return 0.0 if self.ae_km is None else float(self.ae_km)

    def __post_init__(self) -> None:
        """Refuse an open edge.

        Raises:
            RuleError: If the eccentric amplitude is not less than the semimajor axis.
        """
        if self.ae >= self.a:
            raise RuleError(
                'must be less than a_km (the edge eccentricity ae_km/a_km must stay below 1 '
                f'for a closed elliptical edge); got ae_km = {self.ae!r} with '
                f'a_km = {self.a!r}',
                at=('ae_km',),
                reads=('a_km', 'ae_km'),
            )


@dataclass(frozen=True, kw_only=True)
class RingEdgeSigma:
    """The uncertainty of one edge's orbit, as the navigator is told it: the error bars.

    Parameters:
        sigma_a_km: The 1-sigma uncertainty of the semimajor axis, in km.
        sigma_ae_km: The 1-sigma uncertainty of the eccentric amplitude, in km.
        sigma_long_peri_deg: The 1-sigma uncertainty of the pericenter longitude, in
            degrees.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    sigma_a_km: NonNeg | None = optional(
        'idealized',
        'The 1-sigma uncertainty of the semimajor axis, in km.',
        default=0.0,
        editor=EditorHint(minimum=0.0, maximum=1.0e4, decimals=3),
        label='Sigma a (km)',
    )
    sigma_ae_km: NonNeg | None = optional(
        'idealized',
        'The 1-sigma uncertainty of the eccentric amplitude, in km.',
        default=0.0,
        editor=EditorHint(minimum=0.0, maximum=1.0e4, decimals=3),
        label='Sigma ae (km)',
    )
    sigma_long_peri_deg: NonNeg | None = optional(
        'idealized',
        'The 1-sigma uncertainty of the pericenter longitude, in degrees.',
        default=0.0,
        label='Sigma pericenter longitude (deg)',
    )


@dataclass(frozen=True, kw_only=True)
class RingFeatureOrbitSigma(RingEdgeSigma):
    """The orbit uncertainty the navigator is told: the error bars, never the errors.

    The keys of :class:`RingEdgeSigma` are those of the feature's orbit, its inner edge
    for a band.

    Parameters:
        outer_orbit: The uncertainty of a band's outer edge, when it differs from the
            inner edge's.
    """

    outer_orbit: RingEdgeSigma | None = optional(
        'idealized',
        "The 1-sigma uncertainty of the band's outer edge, with the same keys, for a band "
        'whose outer edge is not the orbit widened by a width.',
        when_absent="the outer edge takes the orbit's uncertainty",
    )
