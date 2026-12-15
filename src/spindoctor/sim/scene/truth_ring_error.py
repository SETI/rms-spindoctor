"""The planted errors in a ring feature that go past the mode-1 ellipse.

A feature's catalog is what the navigator is told, and the frame draws the feature with
errors the catalog lacks.  :class:`~spindoctor.sim.scene.truth_ring.RingFeatureOrbitError`
displaces the mode-1 ellipse; its two blocks here add radial modes
(:class:`RingFeatureOrbitErrorMode`) and replace the edge wave
(:class:`RingFeatureOrbitErrorEdgeWave`).  :class:`RingFeatureShapeError` changes the
feature's width, optical depth, and tabulated profile (:class:`RingFeatureProfileError`).
:func:`check_shape_error` refuses a shape error that a feature's kind cannot show or that
draws an unphysical feature.  The navigator never sees any of it.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from typing import Any

from spindoctor.schema import SCHEMA_CONFIG, Float, NonNeg, Positive, RuleError
from spindoctor.sim.scene.declare import EditorHint, declared_value, optional, required
from spindoctor.sim.scene.fields import ring_key_sentence
from spindoctor.sim.scene.idealized_ring_orbit import EdgeWaveDamping, ModeWavenumber

__all__ = [
    'RingFeatureOrbitErrorEdgeWave',
    'RingFeatureOrbitErrorMode',
    'RingFeatureProfileError',
    'RingFeatureShapeError',
    'check_shape_error',
]

_EXTRA_MODES = 'ring_system.features.orbit_error.extra_modes'
_ERROR_EDGE_WAVE = 'ring_system.features.orbit_error.edge_wave'
_SHAPE_ERROR = 'ring_system.features.shape_error'
_PROFILE_ERRORS = 'ring_system.features.shape_error.profile_errors'


@dataclass(frozen=True, kw_only=True)
class RingFeatureOrbitErrorMode:
    """One radial mode drawn in addition to the catalog's modes, on every edge of a feature.

    Parameters:
        m: The mode's azimuthal wavenumber.
        amp_px: The mode's radial amplitude, in ring-plane pixels.
        amp_km: The mode's radial amplitude, in km.
        peri_deg: The longitude of one of the mode's pericenters at the ring epoch, in
            degrees.
        pattern_speed_deg_per_day: The rate at which the pericenter turns, in degrees per
            day.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    m: ModeWavenumber = required(
        'truth',
        "The mode's azimuthal wavenumber, from -90 to 90, as in the catalog's modes: the "
        "edge's radius is the orbit's minus amp times cos(m (longitude - peri)), and for "
        'm = 0, minus amp times cos(peri).',
        label='Wavenumber m',
    )
    amp_px: NonNeg | None = optional(
        'truth',
        ring_key_sentence(_EXTRA_MODES, 'amp_px', more='It is left out when ``amp_km`` is set.'),
        default=0.0,
        editor=EditorHint(minimum=0.0, maximum=1.0e4, decimals=2),
    )
    amp_km: NonNeg | None = optional(
        'truth',
        ring_key_sentence(
            _EXTRA_MODES,
            'amp_km',
            more="It is set in place of ``amp_px`` when the orbit's semimajor axis is in km.",
        ),
        when_absent='``amp_px`` gives the amplitude',
        editor=EditorHint(minimum=0.0, maximum=1.0e4, decimals=2),
    )
    peri_deg: Float | None = optional(
        'truth',
        ring_key_sentence(_EXTRA_MODES, 'peri_deg'),
        default=0.0,
        editor=EditorHint(minimum=-360.0, maximum=360.0, decimals=2),
    )
    pattern_speed_deg_per_day: Float | None = optional(
        'truth',
        ring_key_sentence(
            _EXTRA_MODES,
            'pattern_speed_deg_per_day',
            more="The pericenter moves at this rate over the time from the scene's "
            '``ring_epoch`` to its ``time``.',
        ),
        default=0.0,
        editor=EditorHint(minimum=-1.0e4, maximum=1.0e4, decimals=5),
    )


@dataclass(frozen=True, kw_only=True)
class RingFeatureOrbitErrorEdgeWave:
    """An edge wave drawn in place of the catalog's, on every edge of a feature.

    Parameters:
        amp_px: The wave's radial amplitude at its launch longitude, in ring-plane pixels.
        wavelength_px: The wave's azimuthal wavelength, in ring-plane pixels.
        edge_wave_damping_deg: The wave's azimuthal e-folding length, in degrees.
        lam0_deg: The wave's launch longitude, in degrees.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    amp_px: NonNeg | None = optional(
        'truth',
        ring_key_sentence(_ERROR_EDGE_WAVE, 'amp_px'),
        default=0.0,
    )
    wavelength_px: Positive = required(
        'truth',
        ring_key_sentence(_ERROR_EDGE_WAVE, 'wavelength_px'),
    )
    edge_wave_damping_deg: EdgeWaveDamping = required(
        'truth',
        ring_key_sentence(
            _ERROR_EDGE_WAVE,
            'edge_wave_damping_deg',
            more='It is at most 360/pi, about 114.59, as for the catalog edge wave.',
        ),
    )
    lam0_deg: Float | None = optional(
        'truth',
        ring_key_sentence(_ERROR_EDGE_WAVE, 'lam0_deg'),
        default=0.0,
    )


@dataclass(frozen=True, kw_only=True)
class RingFeatureProfileError:
    """The error in one sample of a tabulated envelope.

    Parameters:
        delta_offset_px: The error added to the sample's offset, in ring-plane pixels.
        delta_offset_km: The error added to the sample's offset, in km.
        delta_level: The error added to the sample's relative optical depth.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    delta_offset_px: Float | None = optional(
        'truth',
        ring_key_sentence(
            _PROFILE_ERRORS,
            'delta_offset_px',
            more='It is left out when ``delta_offset_km`` is set.',
        ),
        default=0.0,
        editor=EditorHint(minimum=-1.0e5, maximum=1.0e5, decimals=2),
        label='Delta offset (px)',
    )
    delta_offset_km: Float | None = optional(
        'truth',
        ring_key_sentence(
            _PROFILE_ERRORS,
            'delta_offset_km',
            more="It is set in place of ``delta_offset_px`` when the profile's offsets are in km.",
        ),
        when_absent='``delta_offset_px`` gives the error on a pixel profile, and a km profile '
        'takes 0',
        editor=EditorHint(minimum=-1.0e9, maximum=1.0e9, decimals=3),
        label='Delta offset (km)',
    )
    delta_level: Float | None = optional(
        'truth',
        "The error added to the sample's relative optical depth. A drawn level stays at "
        'least zero.',
        default=0.0,
        editor=EditorHint(minimum=-1.0e6, maximum=1.0e6, decimals=4),
    )


@dataclass(frozen=True, kw_only=True)
class RingFeatureShapeError:
    """The planted error in a feature's radial shape, which the renderer applies alone.

    The navigator predicts from the catalog's optical depth, width, and profile.  Each
    length is in the unit in which the feature gives that length.

    Parameters:
        delta_tau: The error added to the optical depth.
        delta_width_px: The error added to the band's width, in ring-plane pixels.
        delta_width_km: The error added to the band's width, in km.
        delta_fwhm_px: The error added to a Gaussian envelope's full width at half
            maximum, in ring-plane pixels.
        delta_fwhm_km: The error added to a Gaussian envelope's full width at half
            maximum, in km.
        profile_errors: The error in each sample of a tabulated envelope.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    delta_tau: Float | None = optional(
        'truth',
        'The error added to the optical depth ``tau`` as drawn. The drawn optical depth stays '
        'at least zero.',
        default=0.0,
        editor=EditorHint(minimum=-1.0e4, maximum=1.0e4, decimals=4),
    )
    delta_width_px: Float | None = optional(
        'truth',
        ring_key_sentence(
            _SHAPE_ERROR,
            'delta_width_px',
            more='A ringlet, a gap, or a ramp that sets ``width_px`` takes it, and the drawn '
            'width stays above zero. A band that sets ``outer_orbit`` takes it as a shift of '
            "the drawn outer orbit's semimajor axis, and the navigator predicts from the "
            'catalog outer orbit. An edge or a wave has no width and refuses it.',
        ),
        when_absent="the drawn width is the catalog's",
        editor=EditorHint(minimum=-1.0e4, maximum=1.0e4, decimals=2),
        label='Delta width (px)',
    )
    delta_width_km: Float | None = optional(
        'truth',
        ring_key_sentence(
            _SHAPE_ERROR,
            'delta_width_km',
            more='It is set in place of ``delta_width_px`` on a band whose width, or whose '
            'orbit, is in km.',
        ),
        when_absent="the drawn width is the catalog's",
        editor=EditorHint(minimum=-1.0e5, maximum=1.0e5, decimals=3),
        label='Delta width (km)',
    )
    delta_fwhm_px: Float | None = optional(
        'truth',
        ring_key_sentence(
            _SHAPE_ERROR,
            'delta_fwhm_px',
            more='An envelope that sets ``fwhm_px`` takes it, and the drawn width stays '
            'above zero.',
        ),
        when_absent="the drawn width is the catalog's",
        editor=EditorHint(minimum=-1.0e5, maximum=1.0e5, decimals=2),
        label='Delta FWHM (px)',
    )
    delta_fwhm_km: Float | None = optional(
        'truth',
        ring_key_sentence(
            _SHAPE_ERROR,
            'delta_fwhm_km',
            more='It is set in place of ``delta_fwhm_px`` on an envelope whose width is in km.',
        ),
        when_absent="the drawn width is the catalog's",
        editor=EditorHint(minimum=-1.0e9, maximum=1.0e9, decimals=3),
        label='Delta FWHM (km)',
    )
    profile_errors: tuple[RingFeatureProfileError, ...] | None = optional(
        'truth',
        "The error in each sample of a tabulated envelope's ``profile``, one entry per "
        'sample in the same order. The drawn offsets still increase and the drawn levels '
        'stay at least zero, with one above zero.',
        when_absent="the drawn profile is the catalog's",
    )


def _unit_of(feature: Any, stem: str) -> str | None:
    """The unit of a feature's length, ``'px'`` or ``'km'``; None when both keys are left out."""
    for unit in ('px', 'km'):
        if getattr(feature, f'{stem}_{unit}', None) is not None:
            return unit
    return None


def _refuse_length(feature: Any, error: RingFeatureShapeError, stem: str, what: str) -> None:
    """Check one length error against the feature's length.

    A band given by an outer orbit has its width from the two edges, and the error moves
    the outer edge, so the catalog width is the outer orbit's semimajor axis less the
    orbit's.

    Parameters:
        feature: The feature, which sets ``<stem>_px`` or ``<stem>_km``, or leaves both out.
        error: The feature's shape error.
        stem: ``'width'`` or ``'fwhm'``.
        what: The words for the length in a message, such as ``'width'``.

    Raises:
        RuleError: If the feature has no such length, the error is in the other unit, or the
            drawn length is not above zero.
    """
    values = {unit: getattr(error, f'delta_{stem}_{unit}') for unit in ('px', 'km')}
    given = [unit for unit, value in values.items() if value is not None]
    if not given:
        return
    unit = _unit_of(feature, stem)
    outer = getattr(feature, 'outer_orbit', None) if stem == 'width' else None
    if unit is None and outer is not None:
        unit = outer.unit
        catalog = outer.a - feature.orbit.a
    elif unit is None:
        if stem == 'width' and feature.kind in ('edge', 'wave'):
            reason = f'the {feature.kind} kind has no width key'
        else:
            reason = f'this {feature.kind} does not set {stem}_px or {stem}_km'
        raise RuleError(
            f'sets delta_{stem}_{given[0]}, which changes a {what}; {reason}',
            at=('shape_error', f'delta_{stem}_{given[0]}'),
            reads=('kind', ('shape_error', f'delta_{stem}_{given[0]}')),
        )
    else:
        catalog = float(getattr(feature, f'{stem}_{unit}'))
    other = 'px' if unit == 'km' else 'km'
    if values[other] is not None:
        raise RuleError(
            f'is in {other}, and the feature gives its {what} in {unit}; set '
            f'delta_{stem}_{unit} instead',
            at=('shape_error', f'delta_{stem}_{other}'),
            reads=(f'{stem}_{unit}', ('shape_error', f'delta_{stem}_{other}')),
        )
    drawn = catalog + float(values[unit])
    if drawn <= 0.0:
        raise RuleError(
            f'pushes the drawn {what} to {drawn!r} {unit} (catalog {what} = '
            f'{catalog!r}); the drawn {what} stays above zero',
            at=('shape_error', f'delta_{stem}_{unit}'),
            reads=(f'{stem}_{unit}', ('shape_error', f'delta_{stem}_{unit}')),
        )


def check_shape_error(feature: Any) -> None:
    """Refuse a shape error that the feature's kind cannot show or that draws an unphysical one.

    Parameters:
        feature: A ring feature entry of any kind, whose ``shape_error`` is checked.

    Raises:
        RuleError: If an error is in the unit that the feature does not use, a width error
            is set on a kind or a band without that width, the drawn optical depth is below
            zero, the drawn width is not above zero, or a profile error does not match the
            profile or draws one whose offsets do not increase.
    """
    error: RingFeatureShapeError | None = getattr(feature, 'shape_error', None)
    if error is None:
        return
    delta_tau = float(declared_value(error, 'delta_tau'))
    drawn_tau = float(feature.tau) + delta_tau
    if drawn_tau < 0.0:
        raise RuleError(
            f'pushes the drawn optical depth to {drawn_tau!r} (catalog tau = {feature.tau!r}); '
            'the drawn optical depth stays at least zero',
            at=('shape_error', 'delta_tau'),
            reads=('tau', ('shape_error', 'delta_tau')),
        )
    _refuse_length(feature, error, 'width', 'width')
    _refuse_length(feature, error, 'fwhm', 'width')
    if error.profile_errors is None:
        return
    profile = getattr(feature, 'profile', None)
    if profile is None:
        raise RuleError(
            f'sets profile_errors, which change the samples of a tabulated profile; this '
            f'{feature.kind} does not set a profile',
            at=('shape_error', 'profile_errors'),
            reads=('kind', ('shape_error', 'profile_errors')),
        )
    if len(error.profile_errors) != len(profile):
        raise RuleError(
            f'lists {len(error.profile_errors)} errors for a profile of {len(profile)} '
            'samples; give one error per sample',
            at=('shape_error', 'profile_errors'),
            reads=('profile', ('shape_error', 'profile_errors')),
        )
    if len(profile) < 2 or len({point.offset_px is None for point in profile}) != 1:
        # The envelope refuses a short table or mixed offset units, with its own message, once
        # its parent's checks have returned.
        return
    unit = 'px' if profile[0].offset_px is not None else 'km'
    other = 'px' if unit == 'km' else 'km'
    offsets: list[float] = []
    levels: list[float] = []
    for index, (point, delta) in enumerate(zip(profile, error.profile_errors, strict=True)):
        if getattr(delta, f'delta_offset_{other}') is not None:
            raise RuleError(
                f'is in {other}, and the profile gives its offsets in {unit}; set '
                f'delta_offset_{unit} instead',
                at=('shape_error', 'profile_errors', index, f'delta_offset_{other}'),
                reads=('profile', ('shape_error', 'profile_errors', index)),
            )
        shift = getattr(delta, f'delta_offset_{unit}')
        offsets.append(float(getattr(point, f'offset_{unit}')) + (0.0 if shift is None else shift))
        levels.append(float(point.level) + float(declared_value(delta, 'delta_level')))
    if any(later <= earlier for earlier, later in pairwise(offsets)):
        raise RuleError(
            f'draws a profile whose offsets do not increase from one sample to the next; '
            f'got {offsets!r}',
            at=('shape_error', 'profile_errors'),
            reads=('profile', ('shape_error', 'profile_errors')),
        )
    if min(levels) < 0.0 or max(levels) <= 0.0:
        raise RuleError(
            f'draws a profile whose levels are {levels!r}; every drawn level is at least zero '
            'and one is above zero',
            at=('shape_error', 'profile_errors'),
            reads=('profile', ('shape_error', 'profile_errors')),
        )
