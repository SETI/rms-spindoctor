"""Conversions between a published albedo and the normal albedo of a photometric law.

A geometric albedo is the disc-integrated brightness at zero phase relative to a Lambert
disc of the same cross section.  A normal albedo is the surface's I/F when lit and viewed
head-on at zero phase, where every law is 1.  A law's mean value over a sphere's projected
disc at zero phase is the ratio between the two: the geometric albedo is the normal albedo
times that mean.

The image-side renderer draws a body with the normal albedo, and the navigator's body model
scales its brightness by the geometric albedo.  Both read one published table, so both
convert through the functions here.  The module imports nothing from the simulator, so
either side of the information boundary may import it.
"""

import math
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, TypeAlias

import numpy as np

from spindoctor.support.types import NDArrayFloatType

if TYPE_CHECKING:
    # Imported for the annotation only: the configuration package imports the simulator.
    from spindoctor.config.sections_models import AlbedoMinnaertCurve, AlbedoPhaseCurve

__all__ = [
    'DEFAULT_MINNAERT_K',
    'DEFAULT_PHOTOMETRIC_LAW',
    'METHANE_BAND_MATCH_NM',
    'MINNAERT_CEILING',
    'MethaneBandWarning',
    'MinnaertPhaseProfile',
    'MinnaertPhaseWarning',
    'WeightedMinnaertCurves',
    'body_phase_profile',
    'bracketing_minnaert_curves',
    'derive_geometric_albedo',
    'derive_normal_albedo',
    'disc_nodes',
    'minnaert_curve_albedo',
    'minnaert_phase_profile',
    'phase_curve_disc_reflectance',
    'warn_unmatched_methane_band',
    'zero_phase_disc_mean',
]

#: The scattering law of a body that leaves the law out: lunar-Lambert.  A test checks that it
#: equals ``spindoctor.sim.scene.truth_body.DEFAULT_PHOTOMETRIC_LAW``.
DEFAULT_PHOTOMETRIC_LAW = 'lunar_lambert'
#: The Minnaert exponent of a body that leaves it out.  A test checks that it equals
#: ``spindoctor.sim.scene.truth_body.DEFAULT_MINNAERT_K``.
DEFAULT_MINNAERT_K = 0.5
#: The largest value the Minnaert law takes: the Lommel-Seeliger law's limb value.
MINNAERT_CEILING = 2.0

_LAWS = ('lambert', 'lommel_seeliger', 'minnaert', 'lunar_lambert')
_QUANTITIES = ('geometric_albedo', 'normal_albedo')


def _zero_phase_law(mu: NDArrayFloatType, law: str, minnaert_k: float) -> NDArrayFloatType:
    """A law's value at zero phase, where the incidence and emission cosines are both ``mu``.

    Parameters:
        mu: The cosine of the incidence and of the emission angle, in (0, 1].
        law: One of ``lambert``, ``lommel_seeliger``, ``minnaert``, or ``lunar_lambert``.
        minnaert_k: The Minnaert exponent, read by ``law='minnaert'`` only.

    Returns:
        The law's value at each ``mu``.  The lunar-Lambert blend is the Lommel-Seeliger law
        at zero phase.

    Raises:
        ValueError: On an unknown law name.
    """
    if law == 'lambert':
        return mu
    if law in ('lommel_seeliger', 'lunar_lambert'):
        return np.ones_like(mu)
    if law == 'minnaert':
        return np.asarray(np.minimum(mu ** (2.0 * minnaert_k - 1.0), MINNAERT_CEILING))
    raise ValueError(f'unknown photometric law {law!r}; expected one of {sorted(_LAWS)}')


def zero_phase_disc_mean(law: str, *, minnaert_k: float = DEFAULT_MINNAERT_K) -> float:
    """The law's mean value over a sphere's projected disc at zero phase.

    The mean is taken over the disc's area, where ``mu0 = mu`` at zero phase.

    Parameters:
        law: One of ``lambert``, ``lommel_seeliger``, ``minnaert``, or ``lunar_lambert``.
        minnaert_k: The Minnaert exponent, read by ``law='minnaert'`` only.

    Returns:
        The mean law value: 1 for Lommel-Seeliger and lunar-Lambert, 2/3 for Lambert.  The
        two laws with a mean of 1 return it directly.  Another lookup reuses a cached
        quadrature rule.

    Raises:
        ValueError: On an unknown law name.
    """
    if law in ('lommel_seeliger', 'lunar_lambert'):
        return 1.0
    return _quadrature_disc_mean(law, minnaert_k)


@lru_cache(maxsize=1)
def _disc_quadrature() -> tuple[NDArrayFloatType, NDArrayFloatType]:
    """The 256-point Gauss-Legendre cosines on (0, 1) and their weights over the disc."""
    nodes, weights = np.polynomial.legendre.leggauss(256)
    return 0.5 * (nodes + 1.0), 0.5 * weights


@lru_cache(maxsize=64)
def _quadrature_disc_mean(law: str, minnaert_k: float) -> float:
    """The disc mean of a law that has no closed form here, by quadrature.

    Parameters:
        law: One of ``lambert``, ``lommel_seeliger``, ``minnaert``, or ``lunar_lambert``.
        minnaert_k: The Minnaert exponent, read by ``law='minnaert'`` only.

    Returns:
        The mean law value over the disc's area.

    Raises:
        ValueError: On an unknown law name.
    """
    mu, weights = _disc_quadrature()
    shaded = _zero_phase_law(mu, law, minnaert_k)
    return float(np.sum(weights * 2.0 * mu * shaded))


def _check_quantity(quantity: str) -> None:
    """Refuse a quantity that is not a geometric or a normal albedo.

    Parameters:
        quantity: The quantity a published albedo gives.

    Raises:
        ValueError: On a quantity that is not one of the two.
    """
    if quantity not in _QUANTITIES:
        raise ValueError(
            f'unknown albedo quantity {quantity!r}; expected geometric_albedo or normal_albedo'
        )


def derive_normal_albedo(
    quantity: str,
    value: float,
    *,
    law: str = DEFAULT_PHOTOMETRIC_LAW,
    minnaert_k: float = DEFAULT_MINNAERT_K,
) -> float:
    """The normal albedo a published albedo gives under a photometric law.

    A normal albedo is returned as published.  A geometric albedo is divided by
    :func:`zero_phase_disc_mean`.

    Parameters:
        quantity: ``geometric_albedo`` or ``normal_albedo``, as a row of the albedo table
            gives it.
        value: The published value.
        law: The body's photometric law.
        minnaert_k: The body's Minnaert exponent, read by ``law='minnaert'`` only.

    Returns:
        The normal albedo that renders the published brightness at zero phase.

    Raises:
        ValueError: On a quantity that is not one of the two.
    """
    _check_quantity(quantity)
    if quantity == 'normal_albedo':
        return float(value)
    return float(value / zero_phase_disc_mean(law, minnaert_k=minnaert_k))


def derive_geometric_albedo(
    quantity: str,
    value: float,
    *,
    law: str = DEFAULT_PHOTOMETRIC_LAW,
    minnaert_k: float = DEFAULT_MINNAERT_K,
) -> float:
    """The geometric albedo a published albedo gives under a photometric law.

    A geometric albedo is returned as published.  A normal albedo is multiplied by
    :func:`zero_phase_disc_mean`.

    Parameters:
        quantity: ``geometric_albedo`` or ``normal_albedo``, as a row of the albedo table
            gives it.
        value: The published value.
        law: The body's photometric law.
        minnaert_k: The body's Minnaert exponent, read by ``law='minnaert'`` only.

    Returns:
        The disc-integrated brightness at zero phase, relative to a Lambert disc of the
        same cross section.

    Raises:
        ValueError: On a quantity that is not one of the two.
    """
    _check_quantity(quantity)
    if quantity == 'geometric_albedo':
        return float(value)
    return float(value * zero_phase_disc_mean(law, minnaert_k=minnaert_k))


@lru_cache(maxsize=4)
def _gauss_legendre_rule(order: int) -> tuple[NDArrayFloatType, NDArrayFloatType]:
    """The Gauss-Legendre nodes and weights of an order, shared by every caller.

    Parameters:
        order: The number of nodes.

    Returns:
        The nodes on [-1, 1] and their weights, only read.
    """
    nodes, weights = np.polynomial.legendre.leggauss(order)
    return nodes, weights


def disc_nodes(
    phase_angle: float, *, radial: int = 128, azimuthal: int = 512
) -> tuple[NDArrayFloatType, NDArrayFloatType, NDArrayFloatType, NDArrayFloatType]:
    """Quadrature nodes over a sphere's projected disc, with the sunlit cosines at a phase.

    The disc is the unit circle seen orthographically, with the observer on the z axis and
    the Sun in the x-z plane at the phase angle from the observer.  A node is a point of the
    visible hemisphere, weighted by its share of the disc's area.

    Parameters:
        phase_angle: The phase angle, in radians.
        radial: The number of Gauss-Legendre nodes in the emission cosine.
        azimuthal: The number of equally spaced azimuths.

    Returns:
        The nodes' x coordinates on the disc, their emission cosines ``mu``, their incidence
        cosines ``mu0`` (negative on the night side), and their weights, which sum to 1.
    """
    nodes, weights = _gauss_legendre_rule(radial)
    mu = 0.5 * (nodes + 1.0)
    azimuth = (np.arange(azimuthal) + 0.5) * (2.0 * math.pi / azimuthal)
    radius = np.sqrt(1.0 - mu * mu)
    x = radius[:, None] * np.cos(azimuth)[None, :]
    mu_grid = np.broadcast_to(mu[:, None], x.shape)
    cos_incidence = x * math.sin(phase_angle) + mu_grid * math.cos(phase_angle)
    area = np.broadcast_to((weights * mu)[:, None] / azimuthal, x.shape)
    return x.ravel(), np.array(mu_grid).ravel(), cos_incidence.ravel(), np.array(area).ravel()


@lru_cache(maxsize=64)
def _akimov_disc_mean(phase_angle: float) -> float:
    """The mean over a sphere's projected disc of the Akimov disk function.

    The function is Filacchione et al. 2022, equations 4 to 6, evaluated where the surface
    is sunlit and taken as 0 on the night side.

    Parameters:
        phase_angle: The phase angle, in radians, in (0, pi].

    Returns:
        The area-weighted mean of the disk function over the projected disc, 0 at a phase
        of pi, where no part of the disc is sunlit.
    """
    if phase_angle >= math.pi:
        return 0.0
    x, mu, cos_incidence, weight = disc_nodes(phase_angle)
    lit = cos_incidence > 0.0
    gamma = np.arctan(x / mu)
    cos_beta = np.sqrt(x * x + mu * mu)
    exponent = phase_angle / (math.pi - phase_angle)
    angle = math.pi / (math.pi - phase_angle) * (gamma - 0.5 * phase_angle)
    disk = math.cos(0.5 * phase_angle) * np.cos(angle) * cos_beta**exponent / np.cos(gamma)
    return float(np.sum(weight * np.where(lit, np.maximum(disk, 0.0), 0.0)))


def phase_curve_disc_reflectance(curve: 'AlbedoPhaseCurve', phase_angle: float) -> float:
    """The disc-integrated reflectance a published phase curve gives at a phase.

    Pixel I/F is the disk function times the phase function ``a0 + a1 g + a2 g**2`` (the
    curve's polynomial, with ``g`` in degrees).  The disc's reflectance is the phase
    function times the disk function's mean over the projected disc.  That is a mean I/F
    over the disc, as a geometric albedo is at zero phase.  A phase outside
    the range that the curve's fit covers takes the value at the nearest end of the range.

    Parameters:
        curve: The body's published phase curve.
        phase_angle: The scene's phase angle, in radians.

    Returns:
        The mean I/F over the projected disc.
    """
    g_deg = min(max(abs(math.degrees(phase_angle)), curve.phase_min_deg), curve.phase_max_deg)
    function = curve.a0 + curve.a1 * g_deg + curve.a2 * g_deg**2
    return function * _akimov_disc_mean(math.radians(g_deg))


#: The rounding, in degrees, that a phase stated in degrees picks up on its way through radians.
_PHASE_ROUNDING_DEG = 1e-9

#: The largest distance, in nm, between a methane-band filter's wavelength and that of a
#: methane-band curve measured in the same band.  The bands of the cataloged filters lie 79 nm
#: or more apart (540, 619, 727, and 889 nm), and the filters of a band lie within a few nm of
#: each other.
METHANE_BAND_MATCH_NM = 25.0


class MinnaertPhaseWarning(UserWarning):
    """A scene's phase is outside both its curve's measured range and the profile's range.

    The profile is the body's phase profile, built from its curves of the curve's kind
    (:func:`body_phase_profile`).
    """


class MethaneBandWarning(UserWarning):
    """A methane-band frame takes a curve measured outside the band of its filter."""


#: The measured curves taken by a scene, each with its weight; the weights sum to 1.
WeightedMinnaertCurves: TypeAlias = tuple[tuple['AlbedoMinnaertCurve', float], ...]


@dataclass(frozen=True)
class MinnaertPhaseProfile:
    """How a body's Minnaert coefficient changes with phase, from its curves of one kind.

    The values have an arbitrary scale: a curve reads only their ratios.

    Parameters:
        phase_deg: The phases, in degrees and increasing, at which the profile is sampled.
        value: The profile's value at each phase.
    """

    phase_deg: tuple[float, ...]
    value: tuple[float, ...]

    def at(self, g_deg: float) -> float:
        """The profile's value at a phase, linear between samples and held beyond the ends.

        Parameters:
            g_deg: The phase, in degrees.

        Returns:
            The value.
        """
        return float(np.interp(g_deg, self.phase_deg, self.value))


def _curve_value(curve: 'AlbedoMinnaertCurve', g_deg: float) -> float:
    """A curve's coefficient at a phase: linear between its bins' centers, held beyond them.

    Parameters:
        curve: The measured curve.
        g_deg: The phase, in degrees.

    Returns:
        The coefficient.
    """
    centers = [0.5 * (item.phase_min_deg + item.phase_max_deg) for item in curve.bins]
    return float(np.interp(g_deg, centers, [item.normal_albedo for item in curve.bins]))


def _median_chain(
    members: 'Sequence[tuple[AlbedoMinnaertCurve, float]]', phases: Sequence[float]
) -> MinnaertPhaseProfile:
    """The median of the scaled curves that cover each phase of the chain's range.

    Parameters:
        members: The chained curves, each with its scale.
        phases: The candidate sample phases, in degrees and increasing.

    Returns:
        The profile over the phases from the smallest to the largest measured phase of the
        members.
    """
    low = min(curve.measured_phase_min_deg for curve, _ in members)
    high = max(curve.measured_phase_max_deg for curve, _ in members)
    sampled = [g for g in phases if low <= g <= high]
    values = [
        float(
            np.median(
                [
                    scale * _curve_value(curve, g)
                    for curve, scale in members
                    if curve.measured_phase_min_deg <= g <= curve.measured_phase_max_deg
                ]
            )
        )
        for g in sampled
    ]
    return MinnaertPhaseProfile(phase_deg=tuple(sampled), value=tuple(values))


def _chain_order(curves: 'Sequence[AlbedoMinnaertCurve]') -> 'list[AlbedoMinnaertCurve]':
    """The curves that join the chain, in the order of joining.

    Parameters:
        curves: The curves.

    Returns:
        The curve with the widest measured range, then each remaining curve whose measured
        range overlaps the chain's range the most, until none overlaps it.
    """
    remaining = sorted(
        curves, key=lambda curve: curve.measured_phase_max_deg - curve.measured_phase_min_deg
    )
    chain = [remaining.pop()]
    low, high = chain[0].measured_phase_min_deg, chain[0].measured_phase_max_deg
    while True:
        overlaps = [
            (
                min(high, curve.measured_phase_max_deg) - max(low, curve.measured_phase_min_deg),
                curve,
            )
            for curve in remaining
        ]
        overlaps = [item for item in overlaps if item[0] >= 0.0]
        if not overlaps:
            return chain
        _, joining = max(overlaps, key=lambda item: item[0])
        chain.append(joining)
        remaining.remove(joining)
        low = min(low, joining.measured_phase_min_deg)
        high = max(high, joining.measured_phase_max_deg)


def _sample_phases(curves: 'Sequence[AlbedoMinnaertCurve]') -> list[float]:
    """The phases at which a set of curves is sampled, in ascending order.

    Parameters:
        curves: The curves.

    Returns:
        The ends of their measured ranges and the centers of their bins.
    """
    return sorted(
        {curve.measured_phase_min_deg for curve in curves}
        | {curve.measured_phase_max_deg for curve in curves}
        | {
            0.5 * (item.phase_min_deg + item.phase_max_deg)
            for curve in curves
            for item in curve.bins
        }
    )


@lru_cache(maxsize=16)
def minnaert_phase_profile(curves: 'tuple[AlbedoMinnaertCurve, ...]') -> MinnaertPhaseProfile:
    """The phase profile of a body's curves of one kind, joined where they overlap.

    The profile is sampled at the sample phases: the ends of each chained curve's measured
    range and the centers of its bins.  A curve's value at a phase is interpolated linearly
    between its bins' centers and held beyond them.  The chain starts as the curve with the
    widest measured range.  Next, the remaining curve whose measured range has the largest
    overlap with the chain's range joins the chain.  It is scaled so that the mean of its
    values at the sample phases in the overlap equals the mean of the chain's values there.
    The chain's value at each sample phase is the median of the scaled curves measured
    there.  A curve whose range never overlaps the chain stays out of it.

    Parameters:
        curves: The curves, all continuum curves or all methane-band curves.

    Returns:
        The profile, over the phases covered by the chained curves.
    """
    chain = _chain_order(curves)
    phases = _sample_phases(chain)
    members = [(chain[0], 1.0)]
    for joining in chain[1:]:
        profile = _median_chain(members, phases)
        shared = [
            g
            for g in profile.phase_deg
            if joining.measured_phase_min_deg <= g <= joining.measured_phase_max_deg
        ]
        scale = np.mean([profile.at(g) for g in shared]) / np.mean(
            [_curve_value(joining, g) for g in shared]
        )
        members.append((joining, float(scale)))
    return _median_chain(members, phases)


def body_phase_profile(
    curves: 'Sequence[AlbedoMinnaertCurve]', curve: 'AlbedoMinnaertCurve'
) -> MinnaertPhaseProfile:
    """The phase profile followed by a curve outside its measured range.

    Parameters:
        curves: The body's measured curves.
        curve: One of them.

    Returns:
        The profile of the body's curves of the curve's kind
        (:func:`minnaert_phase_profile`): its continuum curves, or its methane-band curves.
    """
    return minnaert_phase_profile(
        tuple(item for item in curves if item.methane_band == curve.methane_band)
    )


def bracketing_minnaert_curves(
    curves: 'Sequence[AlbedoMinnaertCurve]',
    wavelength_nm: float | None,
    *,
    methane_band: bool,
    curve_wavelength_nm: 'Callable[[AlbedoMinnaertCurve], float]',
    instrument: str | None,
    filter_name: str | None,
) -> WeightedMinnaertCurves:
    """The measured curves of a scene's kind of band that bracket its wavelength, with weights.

    A scene through a curve's filter on any camera listed by the curve takes that curve
    alone, with a weight of 1, as the curve's own frames do.  Every other scene reads the
    curves by wavelength.  A continuum filter reads the continuum curves.  A methane-band
    filter reads the methane-band curves, or the continuum curves when the body has none.
    A scene whose wavelength lies between two of those curves takes both, weighted
    linearly in wavelength: the curve at the nearer wavelength weighs more, and the two
    weights sum to 1.  At 600 nm, between curves at 568.2 and 633.8 nm, the weights are
    0.515 and 0.485.  A scene at a curve's own wavelength or beyond the outermost curve
    takes that one curve, with a weight of 1, and so does a scene whose kind has one
    curve.

    Parameters:
        curves: A body's measured curves, one of which is the row's default.
        wavelength_nm: The effective wavelength of the scene's camera and filter, or None
            for a camera or filter that has none.
        methane_band: Whether the scene's filter passes a methane absorption band.
        curve_wavelength_nm: The wavelength at which a curve lies, in nm
            (:func:`~spindoctor.sim.instruments.passbands.minnaert_curve_wavelength_nm`).
        instrument: The physical camera that took the scene's frame, as a curve's
            ``cameras`` lists it, or None when the scene does not state one.
        filter_name: The scene's filter in its cataloged spelling, as a curve's ``filter``
            states it, or None for the camera's clear filter.

    Returns:
        One or two curves, each with a positive weight, in increasing wavelength.  The
        curve that lists the scene's camera and filter, or the row's default curve when
        ``wavelength_nm`` is None, comes alone with a weight of 1.
    """
    for curve in curves:
        if filter_name is not None and curve.filter == filter_name and instrument in curve.cameras:
            return ((curve, 1.0),)
    if wavelength_nm is None:
        return ((next(curve for curve in curves if curve.default), 1.0),)
    candidates = sorted(
        (
            (curve_wavelength_nm(curve), curve)
            for curve in (
                [curve for curve in curves if curve.methane_band == methane_band]
                or [curve for curve in curves if not curve.methane_band]
            )
        ),
        key=lambda item: item[0],
    )
    if wavelength_nm <= candidates[0][0]:
        return ((candidates[0][1], 1.0),)
    if wavelength_nm >= candidates[-1][0]:
        return ((candidates[-1][1], 1.0),)
    # The curves before index upper lie below the scene's wavelength, so low_nm < high_nm.
    upper = next(index for index, item in enumerate(candidates) if item[0] >= wavelength_nm)
    (low_nm, low), (high_nm, high) = candidates[upper - 1], candidates[upper]
    weight = (wavelength_nm - low_nm) / (high_nm - low_nm)
    return tuple(item for item in ((low, 1.0 - weight), (high, weight)) if item[1] > 0.0)


def warn_unmatched_methane_band(
    curves: WeightedMinnaertCurves,
    wavelength_nm: float | None,
    *,
    name: str,
    curve_wavelength_nm: 'Callable[[AlbedoMinnaertCurve], float]',
) -> None:
    """Warn when a methane-band frame takes a curve measured outside its filter's band.

    A curve was measured in the filter's band when it is a methane-band curve within
    :data:`METHANE_BAND_MATCH_NM` of the filter's wavelength.  When any curve taken by the
    frame was measured outside the band, the call issues one :class:`MethaneBandWarning`.
    A methane-band filter without an effective wavelength takes the row's default curve,
    which is always a continuum curve, so it warns.

    Parameters:
        curves: The curves taken by the frame, each with its weight
            (:func:`bracketing_minnaert_curves`).
        wavelength_nm: The effective wavelength of the frame's methane-band filter, in nm, or
            None for a filter that has none.
        name: The body's name, for the message of the warning.
        curve_wavelength_nm: The wavelength at which a curve lies, in nm
            (:func:`~spindoctor.sim.instruments.passbands.minnaert_curve_wavelength_nm`).
    """
    outside = [
        curve
        for curve, _ in curves
        if not curve.methane_band
        or (
            wavelength_nm is not None
            and abs(curve_wavelength_nm(curve) - wavelength_nm) > METHANE_BAND_MATCH_NM
        )
    ]
    if not outside:
        return
    where = "of the frame's filter" if wavelength_nm is None else f'at {wavelength_nm:g} nm'
    if len(curves) == 1:
        message = (
            f'{name} has no measured disc photometry in the methane band {where}: the disc '
            f'takes the brightness of {outside[0].band}, measured at '
            f'{curve_wavelength_nm(outside[0]):g} nm, outside that band.'
        )
    else:
        (low, _), (high, _) = curves
        which = (
            'both were measured'
            if len(outside) == 2
            else f'the curve at {curve_wavelength_nm(outside[0]):g} nm was measured'
        )
        message = (
            f"{name}'s disc in the methane band {where} takes a brightness interpolated "
            f'between {low.band}, measured at {curve_wavelength_nm(low):g} nm, and '
            f'{high.band}, measured at {curve_wavelength_nm(high):g} nm, and {which} outside '
            'that band.'
        )
    warnings.warn(message, MethaneBandWarning, stacklevel=2)


def _measured_curve_albedo(
    curve: 'AlbedoMinnaertCurve', g_deg: float, *, profile: MinnaertPhaseProfile, name: str
) -> float:
    """The Minnaert coefficient given by one measured curve at a phase.

    Parameters:
        curve: The body's measured Minnaert curve.
        g_deg: The scene's phase angle, in degrees, 0 or more.
        profile: The phase profile followed by the curve outside its measured range.
        name: The body's name, for the message of the warning.

    Returns:
        The coefficient (see :func:`minnaert_curve_albedo`).
    """
    # A phase stated in degrees comes back from radians within rounding of its value, so
    # the ends of the ranges are matched to within that rounding.
    low, high = curve.measured_phase_min_deg, curve.measured_phase_max_deg
    if low - _PHASE_ROUNDING_DEG <= g_deg <= high + _PHASE_ROUNDING_DEG:
        return _curve_value(curve, min(max(g_deg, low), high))
    profile_low, profile_high = profile.phase_deg[0], profile.phase_deg[-1]
    if not profile_low - _PHASE_ROUNDING_DEG <= g_deg <= profile_high + _PHASE_ROUNDING_DEG:
        warnings.warn(
            f'{name} has no measured disc photometry at a phase of {g_deg:g} degrees: the '
            f'measured frames of {curve.band} cover {low:g} to {high:g} degrees, and the '
            f"body's phase profile covers {profile_low:g} to {profile_high:g} degrees. The "
            "disc takes the curve's coefficient at the nearer end of the phase profile's "
            'range.',
            MinnaertPhaseWarning,
            stacklevel=3,
        )
    end = low if g_deg < low else high
    return _curve_value(curve, end) * profile.at(g_deg) / profile.at(end)


def minnaert_curve_albedo(
    curves: WeightedMinnaertCurves,
    phase_angle: float,
    *,
    profile: MinnaertPhaseProfile,
    name: str,
) -> float:
    """The Minnaert coefficient given by a scene's measured curves at a phase.

    The coefficient is the weighted sum of each curve's coefficient at the phase.  Inside a
    curve's measured range its coefficient is interpolated linearly in phase between the
    centers of the curve's bins, and beyond the outermost centers it is the end bin's
    value.  Outside the measured range it follows the body's phase profile, scaled to the
    curve's value at the nearer end of the range, so the coefficient is continuous there.
    Beyond the profile's own range the coefficient holds its value at the profile's nearer
    end.  Each curve whose measured range and the profile's range both leave out the phase
    issues one :class:`MinnaertPhaseWarning`.

    Parameters:
        curves: The body's measured Minnaert curves taken by the scene, each with its
            weight (:func:`bracketing_minnaert_curves`).
        phase_angle: The scene's phase angle, in radians.
        profile: The phase profile followed by the curves outside their measured ranges
            (:func:`body_phase_profile`).  The curves are all of one kind, so they share it.
        name: The body's name, for the message of the warning.

    Returns:
        The coefficient ``K`` of the law ``K * mu0**k * mu**(k - 1)``, with ``k`` the
        weighted sum of the curves' exponents.
    """
    g_deg = abs(math.degrees(phase_angle))
    total = 0.0
    for curve, weight in curves:
        total += weight * _measured_curve_albedo(curve, g_deg, profile=profile, name=name)
    return total
