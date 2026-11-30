"""Unit tests for the finite-column haze reflectance and its helpers."""

import math

import numpy as np
import pytest

from spindoctor.sim.render.bodies.haze_scattering import (
    MultipleScattering,
    effective_cosine,
    grazing_constant,
    haze_reflectance,
    multiple_scattering,
    tangent_reflectance,
    twilight_weight,
)


def _haze(*, phase_deg: float = 60.0) -> MultipleScattering:
    """The multiple-scattering table of a forward-scattering haze like Titan's."""
    return multiple_scattering(
        albedo=0.9, g=0.8, g2=-0.2, g2_fraction=0.1, phase_angle=math.radians(phase_deg)
    )


def _chandrasekhar_h(x: float, albedo: float) -> float:
    """Chandrasekhar's H-function for isotropic scattering, by iterating its equation."""
    nodes, weights = np.polynomial.legendre.leggauss(64)
    nodes = 0.5 * (nodes + 1.0)
    weights = 0.5 * weights
    h = np.ones(nodes.size)
    for _ in range(200):
        integral = (weights * h / (nodes[:, None] + nodes[None, :])).sum(axis=1)
        h = 1.0 / (1.0 - 0.5 * albedo * nodes * integral)
    return float(1.0 / (1.0 - 0.5 * albedo * x * (weights * h / (x + nodes)).sum()))


def test_an_isotropic_layer_scatters_as_chandrasekhar_solved_it() -> None:
    """A semi-infinite isotropic layer's multiple scattering follows the H-functions.

    The exact radiance factor is ``(w / 4) mu0 / (mu0 + mu) H(mu) H(mu0)``, its single
    scattering ``(w / 4) mu0 / (mu0 + mu)`` (Chandrasekhar 1960, ch. IV).
    """
    albedo = 0.9
    mu = 0.5
    mu0 = 0.8
    table = multiple_scattering(albedo=albedo, g=0.0, g2=0.0, g2_fraction=0.0, phase_angle=1.0)
    h_product = _chandrasekhar_h(mu, albedo) * _chandrasekhar_h(mu0, albedo)
    expected = albedo / 4.0 * mu0 / (mu0 + mu) * (h_product - 1.0)
    assert float(table(np.array(1e4), np.array(mu), np.array(mu0))) == pytest.approx(
        expected, rel=5e-3
    )


def test_an_absorbing_haze_scatters_nothing_twice() -> None:
    """At albedo 0 no light is scattered more than once."""
    table = multiple_scattering(albedo=0.0, g=0.8, g2=0.0, g2_fraction=0.0, phase_angle=1.0)
    assert float(table(np.array(10.0), np.array(0.5), np.array(0.5))) == 0.0


def test_a_thin_layer_scatters_twice_as_the_square_of_its_depth() -> None:
    """Below the table, the multiply scattered light falls as the depth squared."""
    table = _haze()
    thin = float(table(np.array(1e-5), np.array(0.5), np.array(0.5)))
    thinner = float(table(np.array(5e-6), np.array(0.5), np.array(0.5)))
    assert thin / thinner == pytest.approx(4.0, rel=1e-9)


def test_the_multiply_scattered_light_keeps_the_forward_peak() -> None:
    """At grazing sun and view, a forward-scattering haze sends more light forward.

    Light scattered twice through small angles still travels near the sun's direction,
    so at high phase the multiple scattering exceeds that at low phase several times.
    """
    mu = np.array(0.15)
    forward = float(_haze(phase_deg=160.0)(np.array(1e4), mu, mu))
    backward = float(_haze(phase_deg=20.0)(np.array(1e4), mu, mu))
    assert forward > 3.0 * backward


def test_a_thin_column_reflects_the_single_scattering_result() -> None:
    """A thin column of optical depth tau reflects albedo * P * tau / 4."""
    tau = 1e-5
    reflectance = haze_reflectance(
        np.array(tau),
        np.array(0.4),
        np.array(0.7),
        albedo=0.9,
        phase_function=2.5,
        multiple=_haze(),
    )
    assert float(reflectance) == pytest.approx(0.9 * 2.5 * tau / 4.0, rel=1e-4)


def test_a_thin_tangent_column_reflects_the_single_scattering_of_its_whole_depth() -> None:
    """A thin, fully lit tangent column of depth tau reflects albedo * P * tau / 4.

    Each half scatters as a column of depth tau / 2, so the far half must count in
    full for the two to add up to the whole column.
    """
    tau = 1e-5
    reflectance = tangent_reflectance(
        np.array(tau),
        np.array(0.4),
        np.array(0.7),
        np.array(0.2),
        albedo=0.9,
        phase_function=2.5,
        multiple=_haze(),
        weight=np.array(1.0),
        weight_far=np.array(1.0),
    )
    assert float(reflectance) == pytest.approx(0.9 * 2.5 * tau / 4.0, rel=1e-4)


def test_the_far_half_shows_through_the_near_half() -> None:
    """The far half adds its single scattering, lit at its incidence, times exp(-tau / 2).

    The near half is left unlit, so the far half is all the light; its column of
    depth tau / 2 scatters ``(albedo / 4) * P * mu0 / (mu0 + mu) * f`` with
    ``f = 1 - exp(-(tau / 2) * (1 + mu / mu0))``.
    """
    albedo = 0.9
    tau = 3.0
    mu = 0.4
    mu0_far = 0.6
    phase_function = 2.5
    reflectance = tangent_reflectance(
        np.array(tau),
        np.array(mu),
        np.array(0.7),
        np.array(mu0_far),
        albedo=albedo,
        phase_function=phase_function,
        multiple=_haze(),
        weight=np.array(0.0),
        weight_far=np.array(1.0),
    )
    scattered = -math.expm1(-0.5 * tau * (1.0 + mu / mu0_far))
    expected = (albedo / 4.0 * phase_function * mu0_far / (mu0_far + mu) * scattered) * math.exp(
        -0.5 * tau
    )
    assert float(reflectance) == pytest.approx(expected, rel=1e-12)


def test_the_effective_cosine_overhead_is_one() -> None:
    """Straight overhead the effective cosine is the cosine itself, 1."""
    assert float(effective_cosine(np.array(1.0), 0.05)) == pytest.approx(1.0, rel=1e-12)


def test_the_grazing_column_is_the_chapman_enhancement() -> None:
    """Toward the horizon the column is sqrt(pi R / (2 H)) times the vertical one."""
    scale_height = 4.0
    radius = 90.0
    c = grazing_constant(scale_height, radius)
    enhancement = 1.0 / float(effective_cosine(np.array(0.0), c))
    assert enhancement == pytest.approx(math.sqrt(math.pi * radius / (2.0 * scale_height)))


def test_the_twilight_weight_is_one_in_sunlight() -> None:
    """Wherever the sun is above the horizon the whole haze column is lit."""
    np.testing.assert_array_equal(twilight_weight(np.array([0.0, 0.2, 1.0]), 0.1), 1.0)


def test_the_twilight_weight_falls_by_e_at_one_wrap_width() -> None:
    """At a solar depression of one wrap width the weight is exp(-1)."""
    delta = 0.1
    weight = twilight_weight(np.array(-math.sin(delta)), delta)
    assert float(weight) == pytest.approx(math.exp(-1.0), rel=1e-12)
