"""Single-scattering photometry of the ring system, at a point and along a ramp.

With ``mu`` the cosine of the angle between the line of sight and the ring plane's
normal, ``mu0 = |sin B_sun|``, the observer on the lit face iff
``sign(B_obs) == sign(B_sun)``, and the phase function ``P(alpha)``, mean 1 over the sphere:

- lit:   ``I = A/4 * P * mu0/(mu0 + mu) * (1 - exp(-tau*(1/mu0 + 1/mu)))``
- unlit: ``I = A/4 * P * mu0/(mu0 - mu) * (exp(-tau/mu0) - exp(-tau/mu))``,
  with the limit ``A/4 * P * (tau/mu) * exp(-tau/mu)`` when ``|mu0 - mu| < 1e-6``.

With the Sun in the ring plane, ``mu0 = 0``, both forms take their limit, 0: the rings
emit nothing.  The renderer gives a system with a vertical thickness a positive ``mu0``
(:func:`~spindoctor.sim.render.rings.planes.ring_thickness_inclinations`), which both
forms turn into a nearly invisible plane.

The transmission is ``exp(-tau/mu)``.  Every form is a sum of exponentials in tau, or
tau times an exponential, so its mean over a stretch where tau changes linearly has a
closed form.  The means here take the stretch's smallest and largest tau and are exact
for any slope, including a steep one where tau changes by hundreds across a pixel; a
slope of zero gives the point value.

Orthographically every line of sight is parallel and ``mu = |sin B_obs|`` everywhere, so
``mu`` is one number.  In perspective each pixel's line of sight meets the plane at its
own angle, so ``mu`` is an array with a value for each point, and the unlit forms take
the limit at each point where ``mu`` comes within the tolerance of ``mu0``.
"""

import numpy as np

from spindoctor.sim.shared.inplace import result_array, ufunc_result
from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType

__all__ = [
    'ring_reflection_factor',
    'ring_reflection_mean',
    'ring_scattering_factor',
    'ring_transmission_mean',
]

# Below this |mu0 - mu| the unlit closed form is numerically indeterminate (0/0) and
# the analytic limit replaces it.
_UNLIT_MU_MATCH_TOL: float = 1e-6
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
