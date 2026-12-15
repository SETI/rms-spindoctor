"""The ring photometry: closed-form means over a linear tau, and multiple scattering."""

import math

import numpy as np
import pytest

from spindoctor.sim.render.rings.photometry import (
    _cell_edges,
    _multiple_scattering_row,
    ring_multiple_scattering,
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


def _h_function(mu0: float, albedo: float) -> float:
    """Chandrasekhar's H function of isotropic scattering, from its integral equation."""
    nodes, weights = np.polynomial.legendre.leggauss(64)
    x, w = (nodes + 1.0) / 2.0, weights / 2.0
    h = np.ones(x.size)
    for _ in range(300):
        h = 1.0 / (
            math.sqrt(1.0 - albedo) + 0.5 * albedo * (w * x * h / (x[:, None] + x[None, :])).sum(1)
        )
    return float(1.0 / (math.sqrt(1.0 - albedo) + 0.5 * albedo * np.sum(w * x * h / (mu0 + x))))


@pytest.mark.parametrize('mu0', [0.02, 0.3, 1.0])
def test_multiple_scattering_of_a_thick_layer_matches_the_h_function(mu0: float) -> None:
    """Viewed along the plane, a thick layer reflects (w0/4) (H(mu0) - 1) in multiple scattering."""
    albedo = 0.5
    solved = _multiple_scattering_row(60.0, mu0, 1e-4, True, np.array([albedo]))[0]
    assert solved == pytest.approx(albedo / 4.0 * (_h_function(mu0, albedo) - 1.0), rel=0.02)


def test_multiple_scattering_of_a_dark_layer_is_the_second_order_term() -> None:
    """For a small albedo the reflected term is (w0^2/8) mu0 ln(1 + 1/mu0)."""
    albedo, mu0 = 0.01, 0.3
    solved = _multiple_scattering_row(60.0, mu0, 1e-4, True, np.array([albedo]))[0]
    assert solved == pytest.approx(albedo**2 / 8.0 * mu0 * math.log(1.0 + 1.0 / mu0), rel=0.03)


@pytest.mark.parametrize('lit', [True, False])
def test_multiple_scattering_is_zero_for_a_black_layer(lit: bool) -> None:
    """A layer of albedo 0 does not scatter light a second time."""
    result = ring_multiple_scattering(_array(1.0), _array(0.0), 0.3, 0.4, lit=lit)
    assert result.tolist() == [0.0]


def test_multiple_scattering_is_zero_with_the_light_in_the_plane() -> None:
    """Light at zero elevation does not light the layer."""
    result = ring_multiple_scattering(_array(1.0), _array(0.5), 0.3, 0.0, lit=True)
    assert result.tolist() == [0.0]


def test_multiple_scattering_is_zero_where_there_is_no_layer() -> None:
    """A point of optical depth 0 does not scatter more than once."""
    result = ring_multiple_scattering(_array(0.0), _array(0.5), 0.3, 0.4, lit=True)
    assert result.tolist() == [0.0]


def test_multiple_scattering_of_an_opaque_layer_does_not_reach_the_far_face() -> None:
    """Light cannot diffuse through an opaque layer to the face that the Sun does not light."""
    result = ring_multiple_scattering(_array(60.0), _array(0.9), 0.3, 0.4, lit=False)
    assert result[0] == pytest.approx(0.0, abs=1e-8)


def test_multiple_scattering_of_a_translucent_layer_reaches_the_far_face() -> None:
    """A layer of optical depth 1 transmits light that scattered more than once."""
    result = ring_multiple_scattering(_array(1.0), _array(0.9), 0.3, 0.4, lit=False)
    assert result[0] > 1e-3


def test_multiple_scattering_stops_growing_in_an_opaque_layer() -> None:
    """Past an optical depth of a few tens, the reflected term takes a limit."""
    result = ring_multiple_scattering(_array(100.0), _array(0.5), 0.3, 0.4, lit=True)
    thick = ring_multiple_scattering(_array(30.0), _array(0.5), 0.3, 0.4, lit=True)
    assert result[0] == pytest.approx(thick[0], rel=1e-3)


@pytest.mark.parametrize('lit', [True, False], ids=['lit', 'unlit'])
def test_multiple_scattering_stays_finite_when_the_sun_grazes_the_layer(lit: bool) -> None:
    """A Sun at a cosine of 1e-15 gives cells of distinct edges and a finite result."""
    edges = _cell_edges(1.0, 1e-15)
    result = ring_multiple_scattering(_array(1.0), _array(0.5), 0.3, 1e-15, lit=lit)
    assert bool(np.all(np.diff(edges) > 0.0))
    assert bool(np.all(np.isfinite(result)))


def test_multiple_scattering_interpolates_between_the_table_albedos() -> None:
    """An albedo between two table nodes gives the layer solved at that albedo."""
    direct = _multiple_scattering_row(2.0, 0.3, 0.2, True, np.array([0.55]))[0]
    result = ring_multiple_scattering(_array(2.0), _array(0.55), 0.2, 0.3, lit=True)
    assert result[0] == pytest.approx(direct, rel=0.02)


def test_multiple_scattering_of_a_small_albedo_follows_its_square() -> None:
    """An albedo of 0.01 gives the layer solved at that albedo, to 10 percent."""
    direct = _multiple_scattering_row(1.0, 0.5, 0.5, True, np.array([0.01]))[0]
    result = ring_multiple_scattering(_array(1.0), _array(0.01), 0.5, 0.5, lit=True)
    assert result[0] == pytest.approx(direct, rel=0.1)


def test_multiple_scattering_interpolates_between_the_table_depths() -> None:
    """An optical depth between two table depths gives the layer solved at that depth."""
    tau = 10.0**-0.3
    direct = _multiple_scattering_row(tau, 0.3, 0.2, True, np.array([0.5]))[0]
    result = ring_multiple_scattering(_array(tau), _array(0.5), 0.2, 0.3, lit=True)
    assert result[0] == pytest.approx(direct, rel=0.02)
