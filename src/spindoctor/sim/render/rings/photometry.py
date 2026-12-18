"""Single- and multiple-scattering photometry of the ring system, at a point and along a ramp.

With ``mu`` the cosine of the angle between the line of sight and the ring plane's
normal, ``mu0 = |sin B_sun|``, the observer on the lit face iff
``sign(B_obs) == sign(B_sun)``, and the phase function ``P(alpha)``, mean 1 over the sphere:

- lit:   ``I = A/4 * P * mu0/(mu0 + mu) * (1 - exp(-tau*(1/mu0 + 1/mu)))``
- unlit: ``I = A/4 * P * mu0/(mu0 - mu) * (exp(-tau/mu0) - exp(-tau/mu))``,
  with the limit ``A/4 * P * (tau/mu) * exp(-tau/mu)`` when ``|mu0 - mu| < 1e-6``.

With the Sun in the ring plane, ``mu0 = 0``, both forms take their limit, 0: the rings
do not emit light.  The renderer gives a system with a vertical thickness a positive ``mu0``
(:func:`~spindoctor.sim.render.rings.planes.ring_thickness_inclinations`).  Both
forms turn it into a nearly invisible plane.

The transmission is ``exp(-tau/mu)``.  Every form is a sum of exponentials in tau, or
tau times an exponential, so its mean over a stretch where tau changes linearly has a
closed form.  The means here take the stretch's smallest and largest tau and are exact
for any slope, including a steep one where tau changes by hundreds across a pixel; a
slope of zero gives the point value.

**Multiple scattering.**  Light that scatters more than once adds to the single-scattering
forms.  :func:`ring_multiple_scattering` computes it for isotropic scattering, as Poulet
et al. (2000, Icarus 145, 147-165, Eqs. 5 and 6) do with Chandrasekhar's X and Y
functions.  For a view along the plane (``mu -> 0``) they give the reflected multiple
scattering ``I/F = (w0/4) (X(mu0) - 1)`` and the transmitted multiple scattering
``I/F = (w0/4) (Y(mu0) - exp(-tau/mu0))``, with ``w0`` the single-scattering albedo.
The function solves the same transfer problem through the layer's source function ``J(t)``.
It satisfies ``J = (w0/4) exp(-t/mu0) + (w0/2) integral J(t') E1(|t - t'|) dt'`` over the
layer.  The light that has scattered more than once is the second part of ``J``.  The observer
at cosine ``mu`` sees ``(1/mu) integral J_multiple(t) exp(-t/mu) dt`` of the near face
(reflected) or of the far face (transmitted).  At ``mu -> 0`` that is ``J_multiple`` at the
face.  It is the pair of Poulet et al. terms.  Poulet et al. note that isotropic scattering
slightly overestimates the multiple scattering of backscattering rings.  The term here is
isotropic as well.  It does not follow the phase function.  The layer's albedo is the
feature's ``albedo``.

Orthographically every line of sight is parallel and ``mu = |sin B_obs|`` everywhere, so
``mu`` is one number.  In perspective each pixel's line of sight meets the plane at its
own angle, so ``mu`` is an array with a value for each point, and the unlit forms take
the limit at each point where ``mu`` comes within the tolerance of ``mu0``.
"""

import functools
from dataclasses import dataclass

import numpy as np
from scipy.special import expn

from spindoctor.sim.scene.declare import declared_value
from spindoctor.sim.scene.truth_ring import DEFAULT_RING_PHASE_POWER_INDEX, RingFeatureEntry
from spindoctor.sim.shared.inplace import result_array, ufunc_result
from spindoctor.sim.shared.lighting import (
    G_RING_PHASE_TERMS,
    PhaseAngle,
    henyey_greenstein_phase,
    multi_term_phase,
    power_law_phase,
)
from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType, NDArrayIntType

__all__ = [
    'RingPhotometry',
    'feature_phase',
    'ring_multiple_scattering',
    'ring_reflection_factor',
    'ring_reflection_mean',
    'ring_scattering_factor',
    'ring_transmission_mean',
]

# Below this |mu0 - mu| the unlit closed form is numerically indeterminate (0/0) and
# the analytic limit replaces it.
_UNLIT_MU_MATCH_TOL: float = 1e-6
# The albedos, and the optical depths per decade, at which the multiple-scattering table
# is solved.  Between them the table is interpolated linearly in the albedo and in the
# logarithm of tau.  Below the table's smallest tau the term is scaled in proportion to tau,
# and above its largest the term takes the largest tau's value.
_ALBEDO_NODES = np.linspace(0.0, 1.0, 11)
_TAU_PER_DECADE = 8
_TAU_LOG_RANGE = (-4.0, 2.0)
# The layer is divided into cells that are thinnest at its faces and grow outward by this
# ratio.  The first cell is this fraction of mu0 (at most 1).  It resolves the sunlit skin of
# the layer and the source function at the face that the observer sees.
_CELL_GROWTH = 1.25
_FIRST_CELL_FRACTION = 0.002
# The first cell is at least this many units of the double-precision spacing of tau wide.  A
# thinner cell is lost when it is taken from tau to mirror the cells onto the far face, and
# two edges coincide.
_FIRST_CELL_MIN_SPACING = 16.0
# Below this argument the series of _exp_minus_tail is used; four terms leave a
# relative error under 2e-10 there.
_SERIES_LIMIT: float = 1e-2


def ring_reflection_factor(
    tau: NDArrayFloatType,
    mu: float | NDArrayFloatType,
    mu0: float,
    *,
    lit: bool,
) -> NDArrayFloatType:
    """The geometric factor of the single-scattering closed forms.

    Multiplied by ``A/4 * P`` this is the emitted intensity: the lit form
    saturates toward ``mu0/(mu0 + mu)`` at high tau, while the unlit form
    peaks at moderate tau and falls to zero for an opaque ring (nothing
    diffuses through) -- the real dark-side inversion.

    Parameters:
        tau: Normal optical depth per pixel (non-negative).
        mu: The viewing cosine, nonzero: one value, or one per point of ``tau``.
        mu0: ``|sin B_sun|``; 0 gives 0.
        lit: Whether the observer sees the lit face
            (``sign(B_obs) == sign(B_sun)``).

    Returns:
        The per-pixel geometric factor.
    """
    # Each form is built in place on this call's own arrays, since the renderer
    # evaluates it over a whole render-grid frame.  Every step is the IEEE operation
    # of the plain closed form, so the factor is unchanged to the last bit, and the
    # result has the plain form's shape and type.
    factor = result_array(tau, mu, mu0)
    if mu0 == 0.0:
        factor.fill(0.0)
        return ufunc_result(factor)
    if lit:
        np.negative(tau, out=factor)
        factor *= 1.0 / mu0 + 1.0 / mu
        np.exp(factor, out=factor)
        np.subtract(1.0, factor, out=factor)
        factor *= mu0 / (mu0 + mu)
        return ufunc_result(factor)
    if isinstance(mu, np.ndarray):
        return _unlit_factor_per_point(tau, mu, mu0)
    if abs(mu0 - mu) < _UNLIT_MU_MATCH_TOL:
        # The mu0 -> mu limit of the unlit form (the closed form is 0/0):
        # (tau / mu) * exp(-tau / mu).
        scaled = np.divide(tau, mu, out=np.empty_like(factor))
        np.negative(scaled, out=factor)
        np.exp(factor, out=factor)
        factor *= scaled
        return ufunc_result(factor)
    np.negative(tau, out=factor)
    factor /= mu0
    np.exp(factor, out=factor)
    behind = np.negative(tau, out=np.empty_like(factor))
    behind /= mu
    np.exp(behind, out=behind)
    factor -= behind
    factor *= mu0 / (mu0 - mu)
    return ufunc_result(factor)


def ring_scattering_factor(
    tau: NDArrayFloatType,
    mu: float | NDArrayFloatType,
    mu0: NDArrayFloatType,
    lit: NDArrayBoolType,
) -> NDArrayFloatType:
    """The single-scattering factor where each point has its own light direction and face.

    This is the form of :func:`ring_reflection_factor` for light that comes from many
    directions at once, as the light of an extended source does.  Each point has its own
    ``mu0`` and its own lit or unlit face.  The factor is built in plain expressions,
    since the points are few against a whole render grid.

    Parameters:
        tau: Normal optical depth per point (non-negative).
        mu: The viewing cosine, nonzero: one value, or one per point.
        mu0: The light's cosine from the ring pole per point, positive.
        lit: Whether the observer sees the face that the light reaches, per point.

    Returns:
        The geometric factor per point.
    """
    # Light in the ring plane (mu0 of 0) contributes zero.
    grazing = mu0 <= 0.0
    mu0 = np.where(grazing, 1.0, mu0)
    lit_form = mu0 / (mu0 + mu) * (1.0 - np.exp(-tau * (1.0 / mu0 + 1.0 / mu)))
    gap = mu0 - mu
    match = np.abs(gap) < _UNLIT_MU_MATCH_TOL
    scaled = tau / mu
    unlit_form = np.where(
        match,
        scaled * np.exp(-scaled),
        (np.exp(-tau / mu0) - np.exp(-scaled)) * (mu0 / np.where(match, 1.0, gap)),
    )
    result: NDArrayFloatType = np.where(grazing, 0.0, np.where(lit, lit_form, unlit_form))
    return result


def _unlit_factor_per_point(
    tau: NDArrayFloatType, mu: NDArrayFloatType, mu0: float
) -> NDArrayFloatType:
    """The unlit factor where each point has its own viewing cosine.

    A point whose cosine is within the tolerance of ``mu0`` takes the limit form.
    """
    gap = mu0 - mu
    match = np.abs(gap) < _UNLIT_MU_MATCH_TOL
    scaled = tau / mu
    limit = scaled * np.exp(-scaled)
    closed = (np.exp(-tau / mu0) - np.exp(-scaled)) * (mu0 / np.where(match, 1.0, gap))
    result: NDArrayFloatType = np.where(match, limit, closed)
    return result


def _mean_exp_fraction(x: NDArrayFloatType) -> NDArrayFloatType:
    """``(1 - exp(-x)) / x`` for ``x >= 0``, which is 1 at ``x = 0``."""
    positive = x > 0.0
    safe = np.where(positive, x, 1.0)
    result: NDArrayFloatType = np.where(positive, -np.expm1(-safe) / safe, 1.0)
    return result


def _exp_minus_tail(x: NDArrayFloatType) -> NDArrayFloatType:
    """``(1 - exp(-x)) / x - exp(-x)`` for ``x >= 0``, by its series near 0."""
    series = x * (0.5 + x * (-1.0 / 3.0 + x * (1.0 / 8.0 - x / 30.0)))
    direct = _mean_exp_fraction(x) - np.exp(-x)
    result: NDArrayFloatType = np.where(x < _SERIES_LIMIT, series, direct)
    return result


def _mean_exp(
    tau_lo: NDArrayFloatType, spread: NDArrayFloatType, rate: float | NDArrayFloatType
) -> NDArrayFloatType:
    """The mean of ``exp(-rate * tau)`` as tau runs linearly over its range."""
    result: NDArrayFloatType = np.exp(-rate * tau_lo) * _mean_exp_fraction(rate * spread)
    return result


def ring_reflection_mean(
    tau_lo: NDArrayFloatType,
    tau_hi: NDArrayFloatType,
    mu: float | NDArrayFloatType,
    mu0: float,
    *,
    lit: bool,
) -> NDArrayFloatType:
    """The mean of :func:`ring_reflection_factor` where tau changes linearly.

    Parameters:
        tau_lo: The smallest optical depth of each stretch (non-negative).
        tau_hi: The largest optical depth of each stretch, at least ``tau_lo``.
        mu: The viewing cosine, nonzero: one value, or one per stretch.
        mu0: ``|sin B_sun|``; 0 gives 0.
        lit: Whether the observer sees the lit face.

    Returns:
        The mean geometric factor of each stretch.
    """
    spread = tau_hi - tau_lo
    if mu0 == 0.0:
        none: NDArrayFloatType = np.zeros_like(spread)
        return none
    if lit:
        mean = 1.0 - _mean_exp(tau_lo, spread, 1.0 / mu0 + 1.0 / mu)
        return mu0 / (mu0 + mu) * mean
    if isinstance(mu, np.ndarray):
        gap = mu0 - mu
        match = np.abs(gap) < _UNLIT_MU_MATCH_TOL
        difference = _mean_exp(tau_lo, spread, 1.0 / mu0) - _mean_exp(tau_lo, spread, 1.0 / mu)
        closed = mu0 / np.where(match, 1.0, gap) * difference
        per_point: NDArrayFloatType = np.where(match, _unlit_limit_mean(tau_lo, spread, mu), closed)
        return per_point
    if abs(mu0 - mu) < _UNLIT_MU_MATCH_TOL:
        return _unlit_limit_mean(tau_lo, spread, mu)
    difference = _mean_exp(tau_lo, spread, 1.0 / mu0) - _mean_exp(tau_lo, spread, 1.0 / mu)
    return mu0 / (mu0 - mu) * difference


def _unlit_limit_mean(
    tau_lo: NDArrayFloatType, spread: NDArrayFloatType, mu: float | NDArrayFloatType
) -> NDArrayFloatType:
    """The mean of ``a * tau * exp(-a * tau)`` with ``a = 1/mu``, the unlit form's limit."""
    rate = 1.0 / mu
    x = rate * spread
    result: NDArrayFloatType = np.exp(-rate * tau_lo) * (
        rate * tau_lo * _mean_exp_fraction(x) + _exp_minus_tail(x)
    )
    return result


def ring_transmission_mean(
    tau_lo: NDArrayFloatType, tau_hi: NDArrayFloatType, mu: float | NDArrayFloatType
) -> NDArrayFloatType:
    """The mean of ``exp(-tau/mu)`` where tau changes linearly.

    Parameters:
        tau_lo: The smallest optical depth of each stretch (non-negative).
        tau_hi: The largest optical depth of each stretch, at least ``tau_lo``.
        mu: The viewing cosine, nonzero: one value, or one per stretch.

    Returns:
        The mean transmission of each stretch.
    """
    return _mean_exp(tau_lo, tau_hi - tau_lo, 1.0 / mu)


def _cell_edges(tau: float, mu0: float) -> NDArrayFloatType:
    """Return the edges of the cells that divide a layer of optical depth ``tau``.

    The cells are thinnest at both faces and grow toward the middle.
    """
    first = max(
        _FIRST_CELL_FRACTION * min(mu0, 1.0), _FIRST_CELL_MIN_SPACING * float(np.spacing(tau))
    )
    half = 0.5 * tau
    edges = [0.0]
    width = first
    while edges[-1] + width < half:
        edges.append(edges[-1] + width)
        width *= _CELL_GROWTH
    # An edge too close to the midpoint would mirror onto it, which makes a zero-width cell.
    if len(edges) > 1 and half - edges[-1] <= _FIRST_CELL_MIN_SPACING * float(np.spacing(tau)):
        edges.pop()
    edges.append(half)
    left = np.array(edges)
    return np.concatenate([left, tau - left[-2::-1]])


def _multiple_scattering_row(
    tau: float, mu0: float, mu: float, lit: bool, albedos: NDArrayFloatType
) -> NDArrayFloatType:
    """Return the multiple-scattering I/F of a layer of one optical depth, at each albedo.

    The source function is solved on cells of constant value with the kernel ``E1`` integrated
    over each cell.  The observer's integral of the multiple-scattering part of the source
    is done with the exponential integrated over each cell.
    """
    edges = _cell_edges(tau, mu0)
    low, high = edges[:-1], edges[1:]
    mid = 0.5 * (low + high)
    distance_low = np.abs(low[np.newaxis, :] - mid[:, np.newaxis])
    distance_high = np.abs(high[np.newaxis, :] - mid[:, np.newaxis])
    kernel = expn(2, np.minimum(distance_low, distance_high)) - expn(
        2, np.maximum(distance_low, distance_high)
    )
    own = np.arange(mid.size)
    kernel[own, own] = 2.0 - expn(2, mid - low) - expn(2, high - mid)
    direct = 0.25 * mu0 * (np.exp(-low / mu0) - np.exp(-high / mu0)) / (high - low)
    if lit:
        weight = np.exp(-low / mu) - np.exp(-high / mu)
    else:
        weight = np.exp(-(tau - high) / mu) - np.exp(-(tau - low) / mu)
    row = np.zeros(albedos.size)
    for index, albedo in enumerate(albedos):
        if albedo == 0.0:
            continue
        source = np.linalg.solve(np.eye(mid.size) - 0.5 * albedo * kernel, albedo * direct)
        row[index] = float(np.sum(weight * (source - albedo * direct)))
    return row


@functools.lru_cache(maxsize=16)
def _multiple_scattering_table(mu0: float, mu: float, lit: bool) -> NDArrayFloatType:
    """Return the multiple-scattering I/F over the table's optical depths and albedos."""
    count = round((_TAU_LOG_RANGE[1] - _TAU_LOG_RANGE[0]) * _TAU_PER_DECADE) + 1
    taus = 10.0 ** np.linspace(_TAU_LOG_RANGE[0], _TAU_LOG_RANGE[1], count)
    table = np.array([_multiple_scattering_row(t, mu0, mu, lit, _ALBEDO_NODES) for t in taus])
    table.setflags(write=False)
    return table


# The number of points that the multiple-scattering interpolation works through at once.
_MULTIPLE_BLOCK = 1_000_000


def ring_multiple_scattering(
    tau: NDArrayFloatType,
    albedo: NDArrayFloatType,
    mu: float,
    mu0: float,
    *,
    lit: bool,
) -> NDArrayFloatType:
    """The I/F of light that scattered more than once in the rings, for isotropic scattering.

    The result is the part of the layer's brightness beyond the single-scattering forms of
    :func:`ring_reflection_factor` times ``A/4 * P``.  It is the multiple scattering of Poulet et
    al. (2000, Icarus 145, 147-165, Eqs. 5 and 6) at any viewing cosine: the light that the
    observer sees leave the lit face (``lit``) or the far face of a layer of normal optical depth
    ``tau`` and single-scattering albedo ``albedo``, lit by the Sun at cosine ``mu0``.  It is
    interpolated from a table that is solved once for each ``mu0``, ``mu``, and face.

    Parameters:
        tau: Normal optical depth per point (non-negative).
        albedo: The single-scattering albedo per point, in [0, 1].
        mu: The viewing cosine, nonzero.  A perspective view, whose cosine differs from point to
            point, is read at one representative value.
        mu0: ``|sin B_sun|``.  A value of 0 gives 0.
        lit: Whether the observer sees the lit face.

    Returns:
        The multiple-scattering I/F per point.
    """
    result = np.zeros_like(tau, dtype=np.float64)
    active = (tau > 0.0) & (albedo > 0.0)
    if mu0 <= 0.0 or not bool(np.any(active)):
        return result
    table = _multiple_scattering_table(float(mu0), float(mu), lit)
    # The points are worked through in blocks, which bounds the temporaries on a large grid.
    where = np.flatnonzero(active)
    squares = _ALBEDO_NODES**2
    for block in np.array_split(where, max(1, -(-where.size // _MULTIPLE_BLOCK))):
        tau_block = tau.flat[block]
        position = np.clip(
            (np.log10(tau_block) - _TAU_LOG_RANGE[0]) * _TAU_PER_DECADE, 0.0, table.shape[0] - 1.0
        )
        below = np.floor(np.minimum(position, table.shape[0] - 1.000001)).astype(int)
        along = position - below
        single = albedo.flat[block].clip(0.0, 1.0)
        scale = single * (_ALBEDO_NODES.size - 1)
        column = np.floor(np.minimum(scale, _ALBEDO_NODES.size - 1.000001)).astype(int)
        # The light scattered more than once starts at the square of the albedo, so the table
        # is interpolated in that square.  A small albedo then gives the square of its ratio to
        # the first node and not the ratio itself.
        across = (single**2 - squares[column]) / (squares[column + 1] - squares[column])
        value = (
            (1.0 - along) * (1.0 - across) * table[below, column]
            + along * (1.0 - across) * table[below + 1, column]
            + (1.0 - along) * across * table[below, column + 1]
            + along * across * table[below + 1, column + 1]
        )
        thin = tau_block < 10.0 ** _TAU_LOG_RANGE[0]
        value[thin] *= tau_block[thin] / 10.0 ** _TAU_LOG_RANGE[0]
        result.flat[block] = value
    return result


@dataclass(frozen=True)
class RingPhotometry:
    """The viewing geometry that the single-scattering closed forms read.

    Parameters:
        mu: The cosine of the angle between the line of sight and the ring plane's
            normal: ``|sin B_obs|`` for an orthographic view, or a render-grid map with
            each pixel's own value for a perspective one.  A footprint reads its pixel
            center's value.
        mu0: ``|sin B_sun|``.
        lit: Whether the observer sees the lit face.
        phase_angle: The phase angle in radians.
        reference_mu: The one viewing cosine at which the multiple-scattering table is read,
            or None to read the median of the map.  A render passes the cosine at the ring
            center.  It is the same for any part of the plane that the grid covers.
    """

    mu: float | NDArrayFloatType
    mu0: float
    lit: bool
    phase_angle: float
    reference_mu: float | None = None

    @functools.cached_property
    def multiple_mu(self) -> float:
        """The one viewing cosine at which the multiple-scattering table is read.

        Orthographically it is the cosine itself.  In perspective it is ``reference_mu``
        when that is given.  Otherwise it is the median of the map's positive finite values.
        """
        if self.reference_mu is not None:
            return float(self.reference_mu)
        if not isinstance(self.mu, np.ndarray):
            return float(self.mu)
        usable = self.mu[np.isfinite(self.mu) & (self.mu > 0.0)]
        return float(np.median(usable)) if usable.size else 1.0

    def mu_at(self, pixels: NDArrayIntType) -> float | NDArrayFloatType:
        """The viewing cosine at render-grid pixels.

        Parameters:
            pixels: Flat render-grid indices.

        Returns:
            The one orthographic value, or each pixel's value from the map.
        """
        if isinstance(self.mu, np.ndarray):
            values: NDArrayFloatType = self.mu.ravel()[pixels]
            return values
        return self.mu


def feature_phase(feature: RingFeatureEntry, phase_angle: PhaseAngle) -> PhaseAngle:
    """Return a feature's phase function at a phase angle.

    A feature that states ``phase_g`` scatters as Henyey-Greenstein.  One that leaves it
    out and is dusty scatters by the G ring's three terms (Hedman and Stark 2015).  Any
    other scatters as the main rings do, by the power law of Poulet et al. (2000).

    Parameters:
        feature: The ring feature.
        phase_angle: The phase angle in radians, one value or an array.

    Returns:
        The phase function, with a mean of 1 over the sphere, of the shape of ``phase_angle``.
    """
    phase_g = feature.phase_g
    if phase_g is not None:
        return henyey_greenstein_phase(float(phase_g), phase_angle)
    if bool(declared_value(feature, 'dusty')):
        return multi_term_phase(G_RING_PHASE_TERMS, phase_angle)
    return power_law_phase(DEFAULT_RING_PHASE_POWER_INDEX, phase_angle)
