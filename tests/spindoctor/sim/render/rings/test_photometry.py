"""The ring photometry: closed-form means over a linear tau, and multiple scattering.

Also the lit and unlit closed forms, the phase function of a feature, and the brightness and
translucency of an edge-on band or ribbon.
"""

import math
from typing import Any

import numpy as np
import pytest
from tests.spindoctor.sim.scenes import (
    render_ring_mapping,
    ring_system_block,
)

from spindoctor.sim.render.rings import photometry as photometry_module
from spindoctor.sim.render.rings import render as render_module
from spindoctor.sim.render.rings import ribbon as ribbon_module
from spindoctor.sim.render.rings import system as system_module
from spindoctor.sim.render.rings.photometry import (
    _cell_edges,
    _multiple_scattering_row,
    ring_multiple_scattering,
    ring_reflection_factor,
    ring_reflection_mean,
    ring_scattering_factor,
    ring_transmission_mean,
)
from spindoctor.sim.render.rings.render import RingSystemMaps
from spindoctor.sim.render.rings.shadows import sun_for_ring_elevation
from spindoctor.sim.render.stages import RenderGrid
from spindoctor.sim.scene.truth_ring import DEFAULT_RING_ALBEDO, DEFAULT_RING_PHASE_POWER_INDEX
from spindoctor.sim.shared.lighting import (
    G_RING_PHASE_TERMS,
    henyey_greenstein_phase,
    multi_term_phase,
    power_law_phase,
)
from spindoctor.sim.shared.ring_projection import RingProjection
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


def test_the_cell_edges_stay_increasing_when_an_edge_lands_next_to_the_midpoint() -> None:
    """A layer of optical depth 1 lit at 2.84 degrees has only cells of positive width.

    The last growing edge falls one step below the midpoint, and its mirror rounds onto the
    midpoint unless the edge is dropped.
    """
    edges = _cell_edges(1.0, math.sin(math.radians(2.8405626770246477)))
    assert float(np.min(np.diff(edges))) > 0.0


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


def _tau_array(*values: float) -> NDArrayFloatType:
    return np.asarray(values, dtype=np.float64)


def test_lit_closed_form() -> None:
    """The lit form as written: mu0/(mu0+mu) * (1 - exp(-tau*(1/mu0 + 1/mu)))."""
    tau, mu, mu0 = 1.0, 0.5, 0.3
    factor = ring_reflection_factor(_tau_array(tau), mu, mu0, lit=True)
    expected = mu0 / (mu0 + mu) * (1.0 - math.exp(-tau * (1.0 / mu0 + 1.0 / mu)))
    assert factor[0] == pytest.approx(expected, rel=1e-12)


def test_unlit_closed_form() -> None:
    """The unlit form as written: mu0/(mu0-mu) * (exp(-tau/mu0) - exp(-tau/mu))."""
    tau, mu, mu0 = 0.5, 0.5, 0.3
    factor = ring_reflection_factor(_tau_array(tau), mu, mu0, lit=False)
    expected = mu0 / (mu0 - mu) * (math.exp(-tau / mu0) - math.exp(-tau / mu))
    assert factor[0] == pytest.approx(expected, rel=1e-12)


def test_unlit_limit_form_at_matched_mu() -> None:
    """|mu0 - mu| < 1e-6 takes the analytic limit (tau/mu) * exp(-tau/mu)."""
    tau, mu = 0.8, 0.5
    factor = ring_reflection_factor(_tau_array(tau), mu, mu, lit=False)
    assert factor[0] == pytest.approx((tau / mu) * math.exp(-tau / mu), rel=1e-12)


def test_unlit_limit_is_continuous_with_the_closed_form() -> None:
    """Just outside the tolerance the closed form approaches the limit."""
    tau, mu = 0.8, 0.5
    limit = ring_reflection_factor(_tau_array(tau), mu, mu, lit=False)
    near = ring_reflection_factor(_tau_array(tau), mu, mu + 2.0e-6, lit=False)
    assert near[0] == pytest.approx(limit[0], rel=1e-4)


def test_unlit_side_inverts_with_tau() -> None:
    """The dark-side inversion: high tau is darker than moderate tau."""
    mu, mu0 = 0.5, 0.3
    moderate = ring_reflection_factor(_tau_array(0.5), mu, mu0, lit=False)
    opaque = ring_reflection_factor(_tau_array(4.0), mu, mu0, lit=False)
    assert opaque[0] < moderate[0]


@pytest.mark.usefixtures('single_scattering')
def test_default_photometry_matches_the_closed_form() -> None:
    """A feature without albedo or phase_g uses A = 0.5 and the main rings' power law."""
    maps = render_ring_mapping(
        (96, 96),
        _system([_ringlet(20.0, 8.0, 1.0)], b_obs=30.0),
        opening_deg_sun=20.0,
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
    )
    mu = math.sin(math.radians(30.0))
    mu0 = math.sin(math.radians(20.0))
    expected = (
        DEFAULT_RING_ALBEDO
        / 4.0
        * power_law_phase(DEFAULT_RING_PHASE_POWER_INDEX, math.radians(10.0))
        * mu0
        / (mu0 + mu)
        * (1.0 - math.exp(-(1.0 / mu0 + 1.0 / mu)))
    )
    # The band interior (full coverage) carries exactly the closed form.
    assert float(maps.intensity.max()) == pytest.approx(expected, rel=1e-9)


def test_default_photometry_adds_multiple_scattering() -> None:
    """The band's interior carries the single-scattering form plus multiple scattering."""
    maps = render_ring_mapping(
        (96, 96),
        _system([_ringlet(20.0, 8.0, 1.0)], b_obs=30.0),
        opening_deg_sun=20.0,
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
    )
    mu = math.sin(math.radians(30.0))
    mu0 = math.sin(math.radians(20.0))
    single = (
        DEFAULT_RING_ALBEDO
        / 4.0
        * power_law_phase(DEFAULT_RING_PHASE_POWER_INDEX, math.radians(10.0))
        * mu0
        / (mu0 + mu)
        * (1.0 - math.exp(-(1.0 / mu0 + 1.0 / mu)))
    )
    multiple = ring_multiple_scattering(
        np.array([1.0]), np.array([DEFAULT_RING_ALBEDO]), mu, mu0, lit=True
    )[0]
    assert float(maps.intensity.max()) == pytest.approx(single + multiple, rel=1e-9)


def _phase_scene_maps(**feature: Any) -> RingSystemMaps:
    """A ringlet of optical depth 1 at B = 30 and phase 0, with ``feature``'s extra keys."""
    return render_ring_mapping(
        (96, 96),
        _system([_ringlet(30.0, 12.0, 1.0, **feature)], b_obs=30.0),
        opening_deg_sun=30.0,
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
    )


@pytest.mark.usefixtures('single_scattering')
def test_a_stated_phase_g_scatters_as_henyey_greenstein() -> None:
    """A feature that sets phase_g is brighter by the ratio of the two phase functions."""
    stated = float(np.max(_phase_scene_maps(phase_g=-0.3).intensity))
    default = float(np.max(_phase_scene_maps().intensity))
    expected = henyey_greenstein_phase(-0.3, 0.0) / power_law_phase(
        DEFAULT_RING_PHASE_POWER_INDEX, 0.0
    )
    assert stated / default == pytest.approx(expected, rel=1e-9)


@pytest.mark.usefixtures('single_scattering')
def test_a_dusty_feature_scatters_by_the_g_ring_terms() -> None:
    """A dusty feature that leaves phase_g out is brighter by the ratio of the two functions."""
    dusty = float(np.max(_phase_scene_maps(dusty=True).intensity))
    default = float(np.max(_phase_scene_maps().intensity))
    expected = multi_term_phase(G_RING_PHASE_TERMS, 0.0) / power_law_phase(
        DEFAULT_RING_PHASE_POWER_INDEX, 0.0
    )
    assert dusty / default == pytest.approx(expected, rel=1e-9)


def test_a_stated_phase_g_overrides_the_dusty_phase_function() -> None:
    """A dusty feature that sets phase_g scatters as the one Henyey-Greenstein term."""
    both = float(np.max(_phase_scene_maps(dusty=True, phase_g=-0.3).intensity))
    stated = float(np.max(_phase_scene_maps(phase_g=-0.3).intensity))
    assert both == pytest.approx(stated, rel=1e-12)


@pytest.mark.usefixtures('single_scattering')
def test_edge_on_band_brightness_is_the_ringlets_own_photometry() -> None:
    """The band's summed brightness is its height times the single-scattering form.

    At column 84 the line of sight runs 2 * sqrt(42^2 - 36^2) px through the ringlet. The slab
    of height 6 px is seen at the viewing cosine height / length. The Sun is 30 degrees above
    the plane. The ringlet takes the main rings' power-law phase function.
    """
    illumination, phase = sun_for_ring_elevation(
        opening_deg_obs=0.0, opening_deg_sun=30.0, node_deg=0.0
    )
    length = 2.0 * math.sqrt(42.0**2 - 36.0**2)
    factor = ring_reflection_factor(
        np.array([1.0]), 6.0 / length, math.sin(math.radians(30.0)), lit=True
    )
    ap = 0.5 / 4.0 * power_law_phase(DEFAULT_RING_PHASE_POWER_INDEX, math.radians(phase))
    summed = float(np.sum(_edge_on_maps(6.0).intensity[:, 84]))
    assert illumination is not None
    assert summed == pytest.approx(6.0 * float(factor[0]) * ap, rel=2e-2)


def test_edge_on_line_thinner_than_a_pixel_emits_light() -> None:
    """A plane 0.1 px thick, seen edge-on, is lit where it covers pixels."""
    assert float(np.max(_edge_on_maps(0.1).intensity)) > 0.0


def _system(
    features: list[dict[str, Any]],
    *,
    b_obs: float = 30.0,
    node: float = 0.0,
    **extra: Any,
) -> dict[str, Any]:
    """A ring_system mapping centered for a 96x96 frame."""
    return ring_system_block(48.0, 48.0, features, opening_deg_obs=b_obs, node_deg=node, **extra)


def _ringlet(a: float, width: float, tau: float, **extra: Any) -> dict[str, Any]:
    feature: dict[str, Any] = {
        'kind': 'ringlet',
        'tau': tau,
        'width_px': width,
        'orbit': {'a_px': a, 'ae_px': 0.0, 'long_peri_deg': 0.0, 'rate_peri_deg_per_day': 0.0},
    }
    feature.update(extra)
    return feature


def _gap(a: float, width: float, tau: float, **extra: Any) -> dict[str, Any]:
    """A gap that takes ``tau`` from the material that it crosses."""
    feature = _ringlet(a, width, tau, **extra)
    feature['kind'] = 'gap'
    return feature


def test_a_ribbon_has_a_depth_where_the_system_has_a_range() -> None:
    """A system of one ribbon gives the depth of every pixel, finite where the ribbon covers."""
    maps = render_ring_mapping(
        (96, 96),
        _system([_ringlet(30.0, 12.0, 1.0)], b_obs=0.0, thickness_km=6.0, range_km=1.0e6),
        km_per_pixel=1.0,
        opening_deg_sun=30.0,
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
    )
    assert maps.depth_km is not None
    assert bool(maps.mask.any())
    assert bool(np.all(np.isfinite(maps.depth_km[maps.mask])))


def _ribbon_depth_offsets(b_obs: float, *, distance: float | None = None) -> NDArrayFloatType:
    """The depth of a thick ringlet's ribbon in the column through the center, less the range."""
    maps = render_ring_mapping(
        (96, 96),
        _system([_ringlet(30.0, 12.0, 1.0)], b_obs=b_obs, thickness_km=12.0, range_km=1.0e6),
        km_per_pixel=1.0,
        opening_deg_sun=30.0,
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
        projection=RingProjection(b_obs, 0.0, distance=distance),
    )
    assert maps.depth_km is not None
    return np.where(maps.mask[:, 48], maps.depth_km[:, 48] - 1.0e6, np.nan)


def test_an_edge_on_ribbon_is_in_front_of_the_ring_center_in_every_row() -> None:
    """Seen exactly edge-on, the near arm is the front-most material of every covered row."""
    offsets = _ribbon_depth_offsets(0.0)
    covered = offsets[np.isfinite(offsets)]
    assert covered.size > 0
    assert float(np.max(covered)) < 0.0
    assert float(np.ptp(covered)) < 0.1


@pytest.mark.parametrize(('b_obs', 'far_only_row'), [(2.0, 40), (-2.0, 54)], ids=['north', 'south'])
def test_a_ribbon_has_the_far_arm_only_where_the_near_arm_does_not_reach(
    b_obs: float, far_only_row: int
) -> None:
    """A row that only the far arm's window reaches is behind the ring center, on the far side."""
    offsets = _ribbon_depth_offsets(b_obs)
    assert offsets[far_only_row] > 0.0
    assert float(np.nanmin(offsets)) < 0.0


def test_a_perspective_edge_on_ribbon_is_in_front_of_the_ring_center() -> None:
    """In perspective the front-most material of a row seen edge-on is nearer than the center."""
    offsets = _ribbon_depth_offsets(0.0, distance=1.0e5)
    covered = offsets[np.isfinite(offsets)]
    assert covered.size > 0
    assert float(np.max(covered)) < 0.0


@pytest.mark.parametrize('distance', [None, 1.0e5], ids=['orthographic', 'perspective'])
def test_a_ribbon_of_zero_optical_depth_covers_no_pixel(distance: float | None) -> None:
    """A transparent ribbon has an empty mask, so it cannot overlap a body."""
    maps = render_ring_mapping(
        (96, 96),
        _system([_ringlet(30.0, 12.0, 0.0)], b_obs=0.0, thickness_km=12.0, range_km=1.0e6),
        km_per_pixel=1.0,
        opening_deg_sun=30.0,
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
        projection=RingProjection(0.0, 0.0, distance=distance),
    )
    assert not bool(maps.mask.any())


def test_a_ribbon_thinner_than_its_height_along_the_line_of_sight_is_translucent() -> None:
    """A ringlet 0.01 px wide and 6 px tall has a line of sight of 0.02 px and is clear.

    The optical depth along it is the normal depth times 0.02 / 6.  A covered row
    transmits 0.997, and the column's summed opacity is about 0.02 px.
    """
    maps = render_ring_mapping(
        (96, 96),
        _system([_ringlet(30.0, 0.01, 1.0)], b_obs=0.0, thickness_km=6.0),
        opening_deg_sun=30.0,
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
    )
    assert _band_height(maps, 48) == pytest.approx(0.02, rel=0.2)


@pytest.mark.parametrize('b_obs', [3.0, -3.0], ids=['north', 'south'])
def test_an_eccentric_ribbon_has_the_chord_of_each_arm_on_its_own_side(b_obs: float) -> None:
    """Pericenter at 90 degrees puts the ringlet 22 px out on one arm and 38 px on the other.

    The far arm reaches farther from the center row.  It lies below the center row for a
    view from the north and above it for a view from the south.
    """
    maps = render_ring_mapping(
        (96, 96),
        _system(
            [
                _ringlet(
                    30.0,
                    4.0,
                    1.0,
                    orbit={
                        'a_px': 30.0,
                        'ae_px': 8.0,
                        'long_peri_deg': 90.0,
                        'rate_peri_deg_per_day': 0.0,
                    },
                )
            ],
            b_obs=b_obs,
            thickness_km=6.0,
        ),
        opening_deg_sun=30.0,
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
    )
    opacity = 1.0 - maps.transmission[:, 48]
    above, below = float(np.sum(opacity[:48])), float(np.sum(opacity[48:]))
    assert math.copysign(1.0, below - above) == math.copysign(1.0, b_obs)
    assert abs(below - above) > 0.3


def test_a_ringlet_that_fills_an_arc_is_not_drawn_as_a_ribbon() -> None:
    """A thick edge-on ringlet limited to an arc leaves the rest of its circle clear."""
    arc = {'lon_start_deg': 80.0, 'lon_end_deg': 100.0}
    full = render_ring_mapping(
        (96, 96),
        _system([_ringlet(30.0, 12.0, 1.0, structure=arc)], b_obs=0.0, thickness_km=6.0),
        opening_deg_sun=30.0,
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
    )
    whole = _edge_on_maps(6.0)
    assert float(np.sum(1.0 - full.transmission)) < 0.5 * float(np.sum(1.0 - whole.transmission))


@pytest.mark.parametrize(
    'features',
    [
        [
            _ringlet(
                30.0,
                12.0,
                1.0,
                structure={'clumps': [{'lam_deg': 100.0, 'fwhm_deg': 20.0, 'tau_gain': 0.5}]},
            )
        ],
        [_ringlet(30.0, 12.0, 1.0, structure={'azimuthal': {'modulation': {'amplitude': 0.3}}})],
        [_ringlet(30.0, 12.0, 1.0), _gap(30.0, 12.0, 1.0)],
    ],
    ids=['clumps', 'azimuthal', 'gap'],
)
def test_a_ringlet_with_structure_or_a_gap_is_not_drawn_as_a_ribbon(
    monkeypatch: pytest.MonkeyPatch, features: list[dict[str, Any]]
) -> None:
    """A ringlet whose clumps, modulation, or gap a ribbon cannot draw stays a plane."""
    drawn: list[object] = []
    original = ribbon_module.feature_ribbons

    def spy(*args: Any, **kwargs: Any) -> Any:
        """Record the call, then draw the ribbon."""
        drawn.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(system_module, 'feature_ribbons', spy)
    render_ring_mapping(
        (96, 96),
        _system(features, b_obs=0.0, thickness_km=6.0),
        opening_deg_sun=30.0,
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
    )
    assert drawn == []


def test_a_ringlet_that_a_density_wave_reaches_is_not_drawn_as_a_ribbon(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The wave's negative lobes subtract from the ringlet, so it is drawn where they can."""
    wave = {
        'kind': 'wave',
        'tau': 0.4,
        'wavelength_px': 6.0,
        'density_wave_damping_px': 12.0,
        'orbit': {'a_px': 20.0, 'ae_px': 0.0, 'long_peri_deg': 0.0, 'rate_peri_deg_per_day': 0.0},
    }
    drawn: list[object] = []
    original = ribbon_module.feature_ribbons

    def spy(*args: Any, **kwargs: Any) -> Any:
        """Record the call, then draw the ribbon."""
        drawn.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(system_module, 'feature_ribbons', spy)
    render_ring_mapping(
        (96, 96),
        _system([wave, _ringlet(30.0, 12.0, 1.0)], b_obs=0.0, thickness_km=6.0),
        opening_deg_sun=30.0,
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
    )
    assert drawn == []


def test_a_ringlet_with_inclination_modes_is_not_drawn_as_a_ribbon(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A warp lifts a ringlet out of the plane, which a ribbon at its orbit's radius cannot draw."""
    orbit = {
        'a_px': 30.0,
        'ae_px': 0.0,
        'long_peri_deg': 0.0,
        'rate_peri_deg_per_day': 0.0,
        'inclination_modes': [{'m': 1, 'amp_px': 2.0}],
    }
    drawn: list[object] = []
    original = ribbon_module.feature_ribbons

    def spy(*args: Any, **kwargs: Any) -> Any:
        """Record the call, then draw the ribbon."""
        drawn.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(system_module, 'feature_ribbons', spy)
    render_ring_mapping(
        (96, 96),
        _system([_ringlet(30.0, 12.0, 1.0, orbit=orbit)], b_obs=0.0, thickness_km=6.0),
        opening_deg_sun=30.0,
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
    )
    assert drawn == []


def test_a_ringlet_beyond_the_propeller_offset_but_in_its_reach_is_not_a_ribbon(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A ringlet two offsets outside the moonlet meets the lobe's tail, so it is a plane."""
    moonlet = {
        'a_px': 20.0,
        'lam_deg': 0.0,
        'radius_px': 0.5,
        'amplitude': 0.0,
        'propeller': {'length_deg': 20.0, 'width_px': 2.0, 'contrast': -0.8},
    }
    drawn: list[object] = []
    original = ribbon_module.feature_ribbons

    def spy(*args: Any, **kwargs: Any) -> Any:
        """Record the call, then draw the ribbon."""
        drawn.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(system_module, 'feature_ribbons', spy)
    render_ring_mapping(
        (96, 96),
        _system([_ringlet(26.0, 2.0, 1.0)], b_obs=0.0, thickness_km=6.0, moonlets=[moonlet]),
        opening_deg_sun=30.0,
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
    )
    assert drawn == []


def test_an_orthographic_ribbon_paints_the_pixel_that_its_end_reaches() -> None:
    """A pixel whose near edge lies inside the ribbon's end is painted, though its center is not.

    The ribbon's outer radius is 30.2 px.  The pixel spans 30.0 to 31.0 px along the major
    axis, and its center at 30.5 px is outside the ribbon.
    """
    maps = render_ring_mapping(
        (96, 96),
        _system([_ringlet(30.0, 0.4, 1.0)], b_obs=0.0, thickness_km=6.0),
        opening_deg_sun=30.0,
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
    )
    assert float(np.sum(1.0 - maps.transmission[:, 78])) > 0.0


def test_an_orthographic_ribbon_end_covers_a_pixel_by_the_length_inside_it() -> None:
    """A pixel just beyond the ribbon's end is covered by the part of its width inside the end.

    The pixel center is 0.125 px past the ribbon's outer radius, so 0.375 of the pixel's
    width lies inside the ribbon.  Its opacity is that share of the opacity of the pixel
    beside it that the ribbon covers across its whole width.  The share holds to within about half
    the spacing of the pixel's lines of sight.
    """
    maps = render_ring_mapping(
        (96, 96),
        _system([_ringlet(23.0, 2.0, 1.0)], b_obs=0.0, thickness_km=2.0),
        opening_deg_sun=30.0,
        center_v=48.0,
        center_u=48.375,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
    )
    end = float(np.max(1.0 - maps.transmission[:, 73]))
    inside = float(np.max(1.0 - maps.transmission[:, 72]))
    assert end / inside == pytest.approx(0.375, abs=0.15)


def test_a_ray_inside_only_the_eccentric_boundary_has_a_span() -> None:
    """A ray that passes outside the mean circle crosses where the boundary bulges.

    The boundary's radius is ``10 + 4 cos(lam)``.  A ray along x at y = 10.5 misses the
    circle of the mean radius 10 and is inside the boundary where it bulges, near x = 5.
    """

    def radius_at(lam: NDArrayFloatType) -> NDArrayFloatType:
        return np.asarray(10.0 + 4.0 * np.cos(lam))

    zero = np.zeros(1)
    start, end = ribbon_module._circle_span(
        (np.array([-50.0]), np.array([10.5]), zero),
        (np.array([1.0]), zero, zero),
        radius_at=radius_at,
        radius_range=(6.0, 14.0),
    )
    assert float(start[0, 0]) < float(end[0, 0])
    for t in (float(start[0, 0]), float(end[0, 0])):
        lam = np.mod(np.arctan2(10.5, -50.0 + t), 2.0 * math.pi)
        assert math.hypot(-50.0 + t, 10.5) == pytest.approx(float(radius_at(lam)), abs=1e-6)


def test_a_ray_beside_the_eccentric_boundary_misses_it() -> None:
    """A ray along x at y = 15 lies beyond the widest radius 14 and has an empty span."""
    zero = np.zeros(1)
    start, end = ribbon_module._circle_span(
        (np.array([-50.0]), np.array([15.0]), zero),
        (np.array([1.0]), zero, zero),
        radius_at=lambda lam: np.asarray(10.0 + 4.0 * np.cos(lam)),
        radius_range=(6.0, 14.0),
    )
    assert float(start[0, 0]) > float(end[0, 0])


def test_the_multiple_scattering_blocks_never_exceed_the_block_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """19 points with a block size of 10 are worked in blocks of at most 10, at the same result."""
    tau = np.linspace(0.1, 3.0, 19)
    albedo = np.full(19, 0.5)
    whole = ring_multiple_scattering(tau, albedo, 0.3, 0.4, lit=True)
    sizes: list[int] = []
    real_split = np.array_split

    def spy(points: Any, count: int) -> list[Any]:
        """Record the size of each block, then split."""
        blocks: list[Any] = real_split(points, count)
        sizes.extend(len(block) for block in blocks)
        return blocks

    monkeypatch.setattr(photometry_module, '_MULTIPLE_BLOCK', 10)
    monkeypatch.setattr(np, 'array_split', spy)
    split = ring_multiple_scattering(tau, albedo, 0.3, 0.4, lit=True)
    assert max(sizes) <= 10
    assert split.tolist() == whole.tolist()


def _edge_on_maps(thickness_km: float | None) -> render_module.RingSystemMaps:
    """A ringlet from 30 to 42 px seen exactly edge-on, with the Sun 30 degrees above it.

    A thickness of None leaves ``thickness_km`` out of the scene.
    """
    extra = {} if thickness_km is None else {'thickness_km': thickness_km}
    return render_ring_mapping(
        (96, 96),
        _system([_ringlet(30.0, 12.0, 1.0)], b_obs=0.0, **extra),
        opening_deg_sun=30.0,
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
    )


def _band_height(maps: render_module.RingSystemMaps, column: int) -> float:
    """The opacity of a column summed over its rows: the height of the band that it crosses."""
    return float(np.sum(1.0 - maps.transmission[:, column]))
