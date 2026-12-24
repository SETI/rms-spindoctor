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
from collections.abc import Sequence
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np

from spindoctor.support.types import NDArrayFloatType

if TYPE_CHECKING:
    # Imported for the annotation only: the configuration package imports the simulator.
    from spindoctor.config.sections_models import AlbedoMinnaertCurve, AlbedoPhaseCurve

__all__ = [
    'DEFAULT_MINNAERT_K',
    'DEFAULT_PHOTOMETRIC_LAW',
    'MINNAERT_CEILING',
    'MinnaertPhaseWarning',
    'derive_geometric_albedo',
    'derive_normal_albedo',
    'disc_nodes',
    'minnaert_curve_albedo',
    'nearest_minnaert_curve',
    'phase_curve_disc_reflectance',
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


class MinnaertPhaseWarning(UserWarning):
    """A scene's phase is outside the range that a measured Minnaert curve's frames cover."""


def nearest_minnaert_curve(
    curves: 'Sequence[AlbedoMinnaertCurve]', wavelength_nm: float | None
) -> 'AlbedoMinnaertCurve':
    """The measured curve whose effective wavelength is nearest a scene's.

    Parameters:
        curves: A body's measured curves, one of which is the row's default.
        wavelength_nm: The effective wavelength of the scene's camera and filter, or None
            for a camera or filter that has none.

    Returns:
        The curve with the nearest wavelength, the first of two that are equally near; the
        row's default curve when ``wavelength_nm`` is None.
    """
    if wavelength_nm is None:
        return next(curve for curve in curves if curve.default)
    return min(curves, key=lambda curve: abs(curve.wavelength_nm - wavelength_nm))


def minnaert_curve_albedo(curve: 'AlbedoMinnaertCurve', phase_angle: float, *, name: str) -> float:
    """The Minnaert coefficient a measured curve gives at a phase.

    The coefficient is interpolated linearly in phase between the centers of the curve's bins.
    Between the end of the measured range and the nearest center it is that bin's value, since
    frames of that bin lie there.  A phase outside the measured range takes the value of the
    nearest end bin and issues one :class:`MinnaertPhaseWarning`.

    Parameters:
        curve: The body's measured Minnaert curve.
        phase_angle: The scene's phase angle, in radians.
        name: The body's name, for the message of the warning.

    Returns:
        The coefficient ``K`` of the law ``K * mu0**k * mu**(k - 1)``, with the curve's ``k``.
    """
    g_deg = abs(math.degrees(phase_angle))
    # A phase stated in degrees comes back from radians within rounding of its value, so
    # the ends of the range are matched to within that rounding.
    low, high = curve.measured_phase_min_deg, curve.measured_phase_max_deg
    if not low - _PHASE_ROUNDING_DEG <= g_deg <= high + _PHASE_ROUNDING_DEG:
        warnings.warn(
            f'{name} has no measured disc photometry at a phase of {g_deg:g} degrees: the '
            f'measured frames cover {low:g} to {high:g} degrees ({curve.band}). The disc takes '
            'the value of the nearest end of that range.',
            MinnaertPhaseWarning,
            stacklevel=2,
        )
        end = curve.bins[0] if g_deg < low else curve.bins[-1]
        return float(end.normal_albedo)
    centers = [0.5 * (item.phase_min_deg + item.phase_max_deg) for item in curve.bins]
    values = [item.normal_albedo for item in curve.bins]
    return float(np.interp(g_deg, centers, values))
