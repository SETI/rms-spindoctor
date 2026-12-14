"""The closed-form means of the ring photometry where optical depth changes linearly."""

import math

import numpy as np
import pytest

from spindoctor.sim.render.rings.photometry import (
    ring_reflection_factor,
    ring_reflection_mean,
    ring_scattering_factor,
    ring_transmission_mean,
)
from spindoctor.support.types import NDArrayFloatType

_SAMPLES = 200_000


def _array(value: float) -> NDArrayFloatType:
    return np.array([value], dtype=np.float64)


def _dense_reflection_mean(tau_lo: float, tau_hi: float, mu: float, mu0: float, lit: bool) -> float:
    """The mean of the point form over a linear tau, by dense midpoint sampling."""
    tau = tau_lo + (np.arange(_SAMPLES) + 0.5) / _SAMPLES * (tau_hi - tau_lo)
    return float(np.mean(ring_reflection_factor(tau, mu, mu0, lit=lit)))


@pytest.mark.parametrize(
    ('mu', 'mu0', 'lit'),
    [(0.5, 0.3, True), (0.5, 0.3, False), (0.4, 0.4, False)],
    ids=['lit', 'unlit', 'unlit_matched_mu'],
)
def test_reflection_mean_matches_dense_sampling(mu: float, mu0: float, lit: bool) -> None:
    """The closed-form mean over tau 0.2 to 1.7 matches the sampled mean."""
    mean = float(ring_reflection_mean(_array(0.2), _array(1.7), mu, mu0, lit=lit)[0])
    assert mean == pytest.approx(_dense_reflection_mean(0.2, 1.7, mu, mu0, lit), rel=1e-9, abs=0.0)


@pytest.mark.parametrize(
    ('mu', 'mu0', 'lit'),
    [(0.5, 0.3, True), (0.5, 0.3, False), (0.4, 0.4, False)],
    ids=['lit', 'unlit', 'unlit_matched_mu'],
)
def test_reflection_mean_of_a_point_is_the_point_value(mu: float, mu0: float, lit: bool) -> None:
    """With no change in tau, the mean is the point form."""
    mean = float(ring_reflection_mean(_array(0.9), _array(0.9), mu, mu0, lit=lit)[0])
    point = float(ring_reflection_factor(_array(0.9), mu, mu0, lit=lit)[0])
    assert mean == pytest.approx(point, rel=1e-14, abs=0.0)


@pytest.mark.parametrize('spread', [0.003, 0.0041], ids=['series', 'direct'])
def test_matched_mu_mean_near_its_series_limit_matches_sampling(spread: float) -> None:
    """Spreads on either side of the series limit (0.004 at mu 0.4) match sampling."""
    mu = 0.4
    mean = float(ring_reflection_mean(_array(0.0), _array(spread), mu, mu, lit=False)[0])
    assert mean == pytest.approx(
        _dense_reflection_mean(0.0, spread, mu, mu, False), rel=1e-9, abs=0.0
    )


def test_transmission_mean_matches_the_integral() -> None:
    """The mean of exp(-tau/mu) over tau 1 to 3 is mu (e^-1/mu - e^-3/mu) / 2."""
    mu = 0.5
    mean = float(ring_transmission_mean(_array(1.0), _array(3.0), mu)[0])
    assert mean == pytest.approx(mu * (math.exp(-2.0) - math.exp(-6.0)) / 2.0, rel=1e-14, abs=0.0)


def test_steep_reflection_mean_stays_finite_and_exact() -> None:
    """A spread of 50 in tau at mu 0.001 (rates near 1e5) gives the exact mean."""
    mu, mu0 = 0.001, 0.003
    mean = float(ring_reflection_mean(_array(0.0), _array(50.0), mu, mu0, lit=False)[0])
    exact = mu0 / (mu0 - mu) * (mu0 / 50.0 - mu / 50.0)
    assert mean == pytest.approx(exact, rel=1e-12, abs=0.0)


# Viewing cosines one per point, the second within the matching tolerance of mu0 = 0.4,
# so an unlit form takes its limit there and its closed form at the other two.
_POINT_MU = np.array([0.3, 0.4 + 5.0e-7, 0.55])
_POINT_MU0 = 0.4


@pytest.mark.parametrize('lit', [True, False], ids=['lit', 'unlit'])
def test_a_per_point_viewing_cosine_gives_each_point_its_own_factor(lit: bool) -> None:
    """A factor with one cosine per point equals the factor at each cosine alone."""
    tau = np.array([0.7, 1.1, 2.3])
    per_point = ring_reflection_factor(tau, _POINT_MU, _POINT_MU0, lit=lit)
    one_at_a_time = [
        float(ring_reflection_factor(_array(t), float(m), _POINT_MU0, lit=lit)[0])
        for t, m in zip(tau, _POINT_MU, strict=True)
    ]
    np.testing.assert_allclose(per_point, one_at_a_time, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize('lit', [True, False], ids=['lit', 'unlit'])
def test_a_per_point_viewing_cosine_gives_each_stretch_its_own_mean(lit: bool) -> None:
    """A mean with one cosine per stretch equals the mean at each cosine alone."""
    tau_lo = np.array([0.2, 0.5, 1.0])
    tau_hi = np.array([1.7, 0.9, 3.0])
    per_point = ring_reflection_mean(tau_lo, tau_hi, _POINT_MU, _POINT_MU0, lit=lit)
    one_at_a_time = [
        float(ring_reflection_mean(_array(lo), _array(hi), float(m), _POINT_MU0, lit=lit)[0])
        for lo, hi, m in zip(tau_lo, tau_hi, _POINT_MU, strict=True)
    ]
    np.testing.assert_allclose(per_point, one_at_a_time, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize(
    ('mu', 'mu0', 'lit'),
    [(0.5, 0.3, True), (0.5, 0.3, False), (0.4, 0.4, False), (0.2, 0.9, True)],
    ids=['lit', 'unlit', 'unlit-equal-cosines', 'lit-steep-light'],
)
def test_scattering_factor_matches_the_scalar_form(mu: float, mu0: float, lit: bool) -> None:
    """The per-point form gives the closed form of a single light direction."""
    tau = np.array([0.0, 0.05, 0.7, 4.0])
    each = ring_scattering_factor(tau, mu, np.full(4, mu0), np.full(4, lit))
    assert each == pytest.approx(ring_reflection_factor(tau, mu, mu0, lit=lit), rel=1e-12)


def test_scattering_factor_is_zero_for_light_in_the_ring_plane() -> None:
    """Light at zero elevation contributes zero, on either face."""
    tau = np.array([0.5, 0.5])
    factor = ring_scattering_factor(tau, 0.4, np.zeros(2), np.array([True, False]))
    assert factor.tolist() == [0.0, 0.0]
