"""The optical-depth ring system: photometry closed forms and compositing.

Pins the single-scattering photometry (lit and unlit closed forms, the
mu0 -> mu limit, the Henyey-Greenstein defaults), the flat-ring regression
identity (at |B| = 90 the projection reduces to sky-plane circles, and the
emission and transmission mix by the annulus coverage exactly), the
per-pixel depth compositing (near arm in front of a body at the ring
center's range, far arm behind), the transmission-screen behavior (a gap
reveals the background; a star behind a tau = 2 ring at B = 30 attenuates
by exp(-4)), and opaque-body star extinction.
"""

import gc
import math
import weakref
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import pytest
from tests.spindoctor.sim.scenes import (
    disc_body,
    frame_scene,
    render_ring_mapping,
    ring_system_block,
    ring_view_mu,
    stage_frame,
    star_entry,
    typed_ring_system,
)

from spindoctor.sim.render.driver import render_scene
from spindoctor.sim.render.radiance.compose import compose_scene_radiance
from spindoctor.sim.render.rings import placement as placement_module
from spindoctor.sim.render.rings import render as render_module
from spindoctor.sim.render.rings import ribbon as ribbon_module
from spindoctor.sim.render.rings import system as system_module
from spindoctor.sim.render.rings.curved import find_curved_pixels
from spindoctor.sim.render.rings.photometry import (
    ring_multiple_scattering,
    ring_reflection_factor,
)
from spindoctor.sim.render.rings.planes import (
    PlaneGroup,
    PlaneInclinations,
    plane_groups,
    ring_thickness_inclinations,
)
from spindoctor.sim.render.rings.render import RingSystemMaps
from spindoctor.sim.render.rings.shadows import RingPlanet, Spheroid, sun_for_ring_elevation
from spindoctor.sim.render.stages import RenderGrid
from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.truth_ring import DEFAULT_RING_ALBEDO, DEFAULT_RING_PHASE_POWER_INDEX
from spindoctor.sim.scene.validate import validate_sim_params
from spindoctor.sim.shared.lighting import (
    G_RING_PHASE_TERMS,
    henyey_greenstein_phase,
    multi_term_phase,
    power_law_phase,
)
from spindoctor.sim.shared.ring import RingInclinationMode, RingOrbit, compute_orbit_radii
from spindoctor.sim.shared.ring_projection import (
    RingProjection,
    ring_plane_from_sky,
    ring_radial_scale,
    ring_view_cosine,
)
from spindoctor.support.types import NDArrayFloatType


def _tau_array(*values: float) -> NDArrayFloatType:
    return np.asarray(values, dtype=np.float64)


# ---------------------------------------------------------------------------
# Photometry closed forms
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Rendered maps
# ---------------------------------------------------------------------------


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


@pytest.mark.parametrize('distance', [None, 120.0], ids=['orthographic', 'perspective'])
def test_feature_annulus_bounding_matches_full_grid_evaluation(
    monkeypatch: pytest.MonkeyPatch, distance: float | None
) -> None:
    """Per-feature radial bounding is exact: bit-identical to full-grid math.

    An inclined, node-rotated, off-center perturbed ringlet whose bounding
    box covers only part of the frame renders the same maps, bit for bit, as
    evaluating every feature over the whole grid -- outside the bounded
    annulus the contribution is exactly zero.  The perspective view, 120 px
    from the ring center, is bounded through the same minima of the radius grid.
    A second, circular ringlet has edges at its exact radial bounds, so pixels
    just outside its band are reached only through the pixel-footprint margin;
    with that margin at zero, their edge coverage is lost.
    """
    shape = (96, 96)
    b_obs = 35.0
    node = 25.0
    center_v, center_u = 40.0, 58.0
    feature = _ringlet(22.0, 6.0, 1.3)
    feature['orbit'] = {
        'a_px': 22.0,
        'ae_px': 1.5,
        'long_peri_deg': 40.0,
        'rate_peri_deg_per_day': 0.0,
        'modes': [{'m': 3, 'amp_px': 0.8, 'peri_deg': 10.0}],
        'edge_wave': {
            'amp_px': 0.6,
            'wavelength_px': 9.0,
            'edge_wave_damping_deg': 30.0,
            'lam0_deg': 45.0,
        },
    }
    system = _system([feature, _ringlet(34.0, 4.0, 0.9)], b_obs=b_obs, node=node)
    system['geometry']['center_v'] = center_v
    system['geometry']['center_u'] = center_u
    view = RingProjection(
        b_obs, node, distance=distance, axis_dv=center_v - 48.0, axis_du=center_u - 48.0
    )
    maps = render_ring_mapping(
        shape, system, center_v=center_v, center_u=center_u, projection=view, grid=RenderGrid(shape)
    )

    monkeypatch.setattr(
        placement_module, 'feature_radial_bounds', lambda *_a, **_k: (0.0, math.inf)
    )
    monkeypatch.setattr(
        placement_module.RadialReach,
        'box',
        lambda _reach, _r_outer: (slice(0, shape[0]), slice(0, shape[1])),
    )
    unbounded = render_ring_mapping(
        shape,
        system,
        center_v=center_v,
        center_u=center_u,
        projection=view,
        grid=RenderGrid(shape),
    )
    np.testing.assert_array_equal(maps.transmission, unbounded.transmission)
    np.testing.assert_array_equal(maps.intensity, unbounded.intensity)


def test_feature_entirely_off_grid_contributes_nothing() -> None:
    """A feature whose projected annulus misses the frame renders no tau."""
    system = _system([_ringlet(5000.0, 10.0, 2.0)])
    maps = render_ring_mapping(
        (96, 96), system, center_v=48.0, center_u=48.0, node_deg=0.0, grid=RenderGrid((96, 96))
    )
    np.testing.assert_array_equal(maps.transmission, np.ones((96, 96)))
    assert not maps.mask.any()


def test_an_outward_edge_stops_at_the_perspective_horizon() -> None:
    """Above the horizon of a perspective view, an outward edge leaves the frame empty.

    Seen at B = 30 degrees from 60 px, the ring plane's horizon lies 34.6 px above
    the ring center, so the top ten rows of the frame see past the plane.  The edge's
    sheet reaches outward without end, and it covers every row below the horizon.
    """
    shape = (96, 96)
    edge = {'kind': 'edge', 'tau': 1.0, 'side': 'out', 'orbit': _ringlet(20.0, 1.0, 1.0)['orbit']}
    maps = render_ring_mapping(
        shape,
        _system([edge]),
        center_v=48.0,
        center_u=48.0,
        projection=RingProjection(30.0, 0.0, distance=60.0),
        grid=RenderGrid(shape),
    )
    assert maps.mask[20:].any()
    np.testing.assert_array_equal(maps.intensity[:10], 0.0)
    np.testing.assert_array_equal(maps.transmission[:10], 1.0)
    assert not maps.mask[:10].any()


def test_radial_bounds_take_in_a_perspective_height_shift() -> None:
    """The radial bounds hold an edge raised by an inclination mode in perspective.

    Seen face-on from 1000 px, a circular edge at 100 px with a 30 px inclination
    mode reaches 103 px where the mode is highest: the shift grows with the radius.
    """
    p, q = RingProjection(90.0, 0.0, distance=1000.0).height_shift()
    orbit = RingOrbit(
        a=100.0,
        ae=0.0,
        long_peri=0.0,
        rate_peri=0.0,
        inclination_modes=(RingInclinationMode(m=1, amp=30.0, node=0.0),),
        height_to_radius=p,
        height_per_radius=q,
    )
    radii = compute_orbit_radii(np.linspace(0.0, 2.0 * math.pi, 3601), orbit, epoch=0.0, time=0.0)
    lo, hi = placement_module.orbit_radial_bounds(orbit)
    assert float(np.max(radii)) <= hi
    assert lo <= float(np.min(radii))


def _face_on_annulus_coverage(a_inner: float, a_outer: float) -> NDArrayFloatType:
    """The one-pixel band coverage of a face-on annulus centered at (48, 48)."""
    coords = np.arange(96, dtype=np.float64) + 0.5
    v_grid, u_grid = np.meshgrid(coords, coords, indexing='ij')
    distances = np.hypot(v_grid - 48.0, u_grid - 48.0)
    inner_shade = np.clip(0.5 + (distances - a_inner), 0.0, 1.0)
    outer_shade = np.clip(0.5 + (a_outer - distances), 0.0, 1.0)
    return cast(NDArrayFloatType, np.minimum(inner_shade, outer_shade))


def test_face_on_transmission_mixes_by_annulus_coverage() -> None:
    """|B| = 90 regression identity: the transmission mixes by coverage.

    A circular ringlet rendered face-on reproduces the sky-plane annulus: the
    ring-plane radius equals the pixel-center distance from the projected center.
    A pixel with coverage ``c`` of the one-pixel band coverage
    ``min(clip(0.5 + (d - a_in), 0, 1), clip(0.5 + (a_out - d), 0, 1))`` passes
    ``c * exp(-tau) + (1 - c)`` of the light behind it, pixel for pixel.
    """
    tau, a_inner, a_outer = 1.7, 20.0, 28.0
    maps = render_ring_mapping(
        (96, 96),
        _system([_ringlet(a_inner, a_outer - a_inner, tau)], b_obs=90.0),
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
    )
    coverage = _face_on_annulus_coverage(a_inner, a_outer)
    expected = coverage * math.exp(-tau) + (1.0 - coverage)
    np.testing.assert_allclose(maps.transmission, expected, atol=1e-12)


@pytest.mark.usefixtures('single_scattering')
def test_face_on_emission_mixes_by_annulus_coverage() -> None:
    """A face-on pixel with band coverage ``c`` emits ``c`` of the full-tau emission."""
    tau, a_inner, a_outer = 1.7, 20.0, 28.0
    maps = render_ring_mapping(
        (96, 96),
        _system([_ringlet(a_inner, a_outer - a_inner, tau)], b_obs=90.0),
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
    )
    full = (
        DEFAULT_RING_ALBEDO
        / 4.0
        * power_law_phase(DEFAULT_RING_PHASE_POWER_INDEX, 0.0)
        * float(ring_reflection_factor(_tau_array(tau), 1.0, 1.0, lit=True)[0])
    )
    coverage = _face_on_annulus_coverage(a_inner, a_outer)
    np.testing.assert_allclose(maps.intensity, coverage * full, atol=1e-12)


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


def test_inclined_system_foreshortens_the_minor_axis() -> None:
    """At B = 30, node = 0 the projected band compresses by sin(B) along v."""
    maps = render_ring_mapping(
        (96, 96),
        _system([_ringlet(24.0, 2.0, 1.0)], b_obs=30.0),
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
    )
    vs, us = np.where(maps.mask)
    half_v = float(np.max(np.abs(vs + 0.5 - 48.0)))
    half_u = float(np.max(np.abs(us + 0.5 - 48.0)))
    assert half_u == pytest.approx(26.0, abs=1.0)
    assert half_v == pytest.approx(26.0 * math.sin(math.radians(30.0)), abs=1.0)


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
    """The opacity of a column summed over its rows: the height of the band it crosses."""
    return float(np.sum(1.0 - maps.transmission[:, column]))


def test_edge_on_band_follows_the_planted_orbit_error() -> None:
    """The band of a 6 px tall ringlet ends at its displaced outer edge.

    The orbit error moves the 30 to 42 px ringlet in by 20 px. The band reaches 22 px from the
    ring center. Column 60 is inside it and column 80 is outside it.
    """
    maps = render_ring_mapping(
        (96, 96),
        _system(
            [_ringlet(30.0, 12.0, 1.0, orbit_error={'delta_a_px': -20.0})],
            b_obs=0.0,
            thickness_km=6.0,
        ),
        opening_deg_sun=30.0,
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
    )
    assert _band_height(maps, 60) == pytest.approx(6.0, rel=2e-2)
    assert _band_height(maps, 80) == 0.0


def test_edge_on_band_follows_the_planted_width_error() -> None:
    """The band of a 6 px tall ringlet ends at its drawn outer edge, not its catalog one.

    The width error narrows the 30 to 42 px ringlet to 30 to 34 px. Column 84 is 36 px from
    the ring center. The band does not reach it. Column 78 is 30 px from the ring center. The
    band reaches it.
    """
    maps = render_ring_mapping(
        (96, 96),
        _system(
            [_ringlet(30.0, 12.0, 1.0, shape_error={'delta_width_px': -8.0})],
            b_obs=0.0,
            thickness_km=6.0,
        ),
        opening_deg_sun=30.0,
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
    )
    assert _band_height(maps, 84) == 0.0
    assert _band_height(maps, 79) > 0.0


def test_plane_elevation_follows_the_planted_mode() -> None:
    """A planted mode that widens the drawn orbit lowers the sine of the plane's elevation."""
    plain = _system([_ringlet(30.0, 12.0, 1.0)], b_obs=0.0, thickness_km=6.0)
    hidden = _system(
        [
            _ringlet(
                30.0,
                12.0,
                1.0,
                orbit_error={'extra_modes': [{'m': 7, 'amp_px': 6.0, 'peri_deg': 0.0}]},
            )
        ],
        b_obs=0.0,
        thickness_km=6.0,
    )
    sines = [
        ring_thickness_inclinations(typed_ring_system(block), km_per_pixel=1.0).system
        for block in (plain, hidden)
    ]
    assert sines[1] < sines[0]


def test_edge_on_plane_is_lit_whichever_side_the_sun_is_on() -> None:
    """A plane seen exactly edge-on takes the lit form with the Sun below it too."""
    above = _edge_on_maps(6.0)
    below = render_ring_mapping(
        (96, 96),
        _system([_ringlet(30.0, 12.0, 1.0)], b_obs=0.0, thickness_km=6.0),
        opening_deg_sun=-30.0,
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
    )
    assert float(np.max(np.abs(below.intensity - above.intensity))) < 1e-9


def test_edge_on_line_is_centered_on_the_ring_center() -> None:
    """The edge-on band is symmetric about the ring center's row."""
    rows = np.flatnonzero(_edge_on_maps(6.0).mask.any(axis=1))
    assert float(rows[0] + rows[-1] + 1) == 96.0


@pytest.mark.parametrize('height_px', [0.1, 1.0, 6.0])
def test_edge_on_band_height_is_the_height_at_any_size(height_px: float) -> None:
    """A band's opacity, summed across it, is its height whether it is thinner than a pixel or not.

    Column 84 is 36 px from the ring center, inside the ringlet's 30 to 42 px band, where the
    line of sight runs 43 px through it and the optical depth along it is 7. The band is
    opaque there. Its summed opacity is its height.
    """
    assert _band_height(_edge_on_maps(height_px), 84) == pytest.approx(height_px, rel=2e-2)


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


def test_a_ringlet_with_zero_thickness_renders_as_one_without() -> None:
    """A thickness of 0 is the thin plane: it is not drawn as a band."""
    zero = _edge_on_maps(0.0)
    absent = _edge_on_maps(None)
    assert bool(np.array_equal(zero.intensity, absent.intensity))
    assert bool(np.array_equal(zero.transmission, absent.transmission))


def test_a_tilted_view_far_above_the_band_draws_the_plane() -> None:
    """At 30 degrees a 6 px tall ringlet is the plane and not a band: the plane's ellipse shows."""
    maps = render_ring_mapping(
        (96, 96),
        _system([_ringlet(30.0, 12.0, 1.0)], b_obs=30.0, thickness_km=6.0),
        opening_deg_sun=30.0,
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
    )
    assert int(np.flatnonzero(maps.mask.any(axis=1)).size) > 30


def _edge_on_maps_in_view(
    thickness_km: float | None, *, b_obs: float, distance: float | None
) -> render_module.RingSystemMaps:
    """The edge-on ringlet of :func:`_edge_on_maps` at an opening angle, in a chosen view.

    A distance of None is the orthographic view.
    """
    extra = {} if thickness_km is None else {'thickness_km': thickness_km}
    return render_ring_mapping(
        (96, 96),
        _system([_ringlet(30.0, 12.0, 1.0)], b_obs=b_obs, **extra),
        opening_deg_sun=30.0,
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
        projection=RingProjection(b_obs, 0.0, distance=distance),
    )


# The perspective view of 1e5 px puts the lines of sight within 5e-4 degrees of parallel across
# the 96 px frame. The band's summed brightness and opacity then equal the orthographic band's
# to 1e-2 in a column, where the measured difference is about 1e-3.
_LONG_RANGE = 1.0e5


@pytest.mark.usefixtures('single_scattering')
def test_a_perspective_ribbon_between_two_probe_rows_still_paints_its_pixels() -> None:
    """A ribbon 0.1 px tall whose center is 0.375 px from a pixel center is crossed by a ray.

    No ray through the pixel center, or one pixel beside it, meets the ribbon.  The ray of the
    pixel's sample grid at 0.375 px does.
    """
    maps = render_ring_mapping(
        (96, 96),
        _system([_ringlet(30.0, 12.0, 1.0)], b_obs=0.0, thickness_km=0.1, range_km=1.0e6),
        km_per_pixel=1.0,
        opening_deg_sun=30.0,
        center_v=48.125,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
        projection=RingProjection(0.0, 0.0, distance=_LONG_RANGE),
    )
    assert bool(maps.mask.any())


@pytest.mark.usefixtures('single_scattering')
def test_a_perspective_ribbon_centered_on_a_pixel_row_still_paints_its_pixels() -> None:
    """A ribbon 0.1 px tall centered on a pixel row lies 0.125 px from the nearest rays.

    The pixel's rays straddle the ribbon, and it is still drawn.
    """
    maps = render_ring_mapping(
        (96, 96),
        _system([_ringlet(30.0, 12.0, 1.0)], b_obs=0.0, thickness_km=0.1, range_km=1.0e6),
        km_per_pixel=1.0,
        opening_deg_sun=30.0,
        center_v=48.5,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
        projection=RingProjection(0.0, 0.0, distance=_LONG_RANGE),
    )
    assert bool(maps.mask.any())


def _ribbon_opacity_in_column(thickness_km: float) -> float:
    """The opacity summed over the rows of a column across a thin edge-on perspective ribbon."""
    maps = render_ring_mapping(
        (96, 96),
        _system(
            [_ringlet(36.0, 12.0, 1.0e-4)], b_obs=0.0, thickness_km=thickness_km, range_km=1.0e6
        ),
        km_per_pixel=1.0,
        opening_deg_sun=30.0,
        center_v=48.5,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
        projection=RingProjection(0.0, 0.0, distance=_LONG_RANGE),
    )
    return float(np.sum(1.0 - maps.transmission[:, 84]))


@pytest.mark.usefixtures('single_scattering')
def test_a_ribbon_under_the_sampling_floor_keeps_the_optical_depth_along_its_chord() -> None:
    """Along a chord, a ribbon half the sampled height has the opacity of one at the floor.

    A ribbon 0.125 px tall and one 0.25 px tall, the sampling floor, are optically thin.  The
    opacity summed across a column is the mass in the ribbon's path, ``tau * L``, for both.
    """
    assert _ribbon_opacity_in_column(0.125) == pytest.approx(
        _ribbon_opacity_in_column(0.25), rel=0.05
    )


def test_a_perspective_ribbon_is_the_same_in_small_batches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Taking the fine pass of the ribbon a few pixels at a time gives the same maps.

    Each ray reads the multiple-scattering table at its own viewing cosine, so the batch does
    not change a ray's value.
    """
    whole = _edge_on_maps_in_view(6.0, b_obs=0.0, distance=_LONG_RANGE)
    monkeypatch.setattr(ribbon_module, '_FINE_BATCH', 7)
    batched = _edge_on_maps_in_view(6.0, b_obs=0.0, distance=_LONG_RANGE)
    assert bool(np.array_equal(whole.mask, batched.mask))
    np.testing.assert_allclose(batched.intensity, whole.intensity, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(batched.transmission, whole.transmission, rtol=1e-12)


def test_perspective_ribbon_at_long_range_equals_the_orthographic_band() -> None:
    """From 1e5 px the perspective band matches the orthographic band to 1e-2 in a column."""
    ortho = _edge_on_maps_in_view(6.0, b_obs=0.0, distance=None)
    persp = _edge_on_maps_in_view(6.0, b_obs=0.0, distance=_LONG_RANGE)
    assert _band_height(persp, 84) == pytest.approx(_band_height(ortho, 84), rel=1e-2)
    assert float(np.sum(persp.intensity[:, 84])) == pytest.approx(
        float(np.sum(ortho.intensity[:, 84])), rel=1e-2
    )


def test_orthographic_ribbon_is_the_band_of_the_orthographic_renderer() -> None:
    """An eccentric ringlet 6 px tall, seen edge-on at 25 degrees of node, sums to fixed totals.

    The totals are those of the band, in which a chord shorter than the ribbon's height is
    translucent in proportion to its length.
    """
    maps = render_ring_mapping(
        (96, 96),
        _system(
            [
                _ringlet(
                    30.0,
                    12.0,
                    1.0,
                    orbit={
                        'a_px': 30.0,
                        'ae_px': 1.0,
                        'long_peri_deg': 20.0,
                        'rate_peri_deg_per_day': 0.0,
                    },
                )
            ],
            b_obs=0.0,
            thickness_km=6.0,
        ),
        opening_deg_sun=30.0,
        center_v=48.0,
        center_u=48.0,
        node_deg=25.0,
        grid=RenderGrid((96, 96)),
    )
    assert float(np.sum(maps.intensity)) == pytest.approx(112.9500255833337, rel=1e-12)
    assert float(np.sum(maps.transmission)) == pytest.approx(8717.150362939174, rel=1e-12)
    assert int(np.sum(maps.mask)) == 591


def test_perspective_edge_on_ringlet_draws_a_band_of_its_height() -> None:
    """In perspective the 6 px tall ringlet is an opaque band 6 px high where it is crossed."""
    persp = _edge_on_maps_in_view(6.0, b_obs=0.0, distance=_LONG_RANGE)
    assert _band_height(persp, 84) == pytest.approx(6.0, rel=2e-2)


def test_perspective_ringlet_with_zero_thickness_renders_as_one_without() -> None:
    """A thickness of 0 is the thin plane in perspective as well: no band is drawn."""
    zero = _edge_on_maps_in_view(0.0, b_obs=0.0, distance=300.0)
    absent = _edge_on_maps_in_view(None, b_obs=0.0, distance=300.0)
    assert bool(np.array_equal(zero.intensity, absent.intensity))
    assert bool(np.array_equal(zero.transmission, absent.transmission))


def test_perspective_view_far_above_the_band_draws_the_plane() -> None:
    """At 30 degrees in perspective a 6 px tall ringlet is the plane and not a band."""
    maps = _edge_on_maps_in_view(6.0, b_obs=30.0, distance=300.0)
    assert int(np.flatnonzero(maps.mask.any(axis=1)).size) > 30


def test_edge_on_line_thinner_than_a_pixel_ends_at_the_outer_edge() -> None:
    """A band 0.1 px high covers its columns inside the outer edge and none beyond it.

    The ringlet ends 42 px from the center, which lies between columns 47 and 48, so columns
    91 and above lie outside it, and so do columns 4 and below.
    """
    opacity = 1.0 - _edge_on_maps(0.1).transmission
    assert float(np.max(opacity[:, 7:90])) > 0.0
    assert float(np.max(opacity[:, 91:])) == 0.0
    assert float(np.max(opacity[:, :4])) == 0.0


def test_edge_on_system_with_no_thickness_draws_nothing() -> None:
    """A plane of thickness 0 seen exactly edge-on has no width and covers no pixel."""
    maps = _edge_on_maps(0.0)
    assert bool(np.all(np.isfinite(maps.intensity)))
    assert bool(np.all(np.isfinite(maps.transmission)))
    assert not bool(maps.mask.any())


def test_edge_on_system_that_leaves_thickness_out_is_a_thin_plane() -> None:
    """A scene with no ``thickness_km`` has thickness 0: it draws nothing edge-on."""
    maps = _edge_on_maps(None)
    assert not bool(maps.mask.any())
    assert float(np.sum(1.0 - maps.transmission)) == 0.0


def test_moonlet_only_system_lit_edge_on_stays_finite() -> None:
    """A system with only moonlets, with the Sun in the ring plane, emits no ring light."""
    moonlet = {'a_px': 28.0, 'lam_deg': 153.4, 'amplitude': 1.0}
    maps = render_ring_mapping(
        (96, 96),
        _system([], b_obs=30.0, moonlets=[moonlet]),
        opening_deg_sun=0.0,
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
    )
    assert bool(np.all(np.isfinite(maps.intensity)))
    assert bool(np.all(np.isfinite(maps.transmission)))


def test_edge_on_line_thinner_than_a_pixel_emits_light() -> None:
    """A plane 0.1 px thick, seen edge-on, is lit where it covers pixels."""
    assert float(np.max(_edge_on_maps(0.1).intensity)) > 0.0


def test_opening_angle_inside_the_thickness_limit_draws_the_edge_on_line() -> None:
    """An opening angle of 0.001 degrees, below the 6 px thick plane's limit, matches B = 0."""
    edge_on = _edge_on_maps(6.0)
    tilted = render_ring_mapping(
        (96, 96),
        _system([_ringlet(30.0, 12.0, 1.0)], b_obs=0.001, thickness_km=6.0),
        opening_deg_sun=30.0,
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
    )
    assert float(np.max(np.abs(tilted.intensity - edge_on.intensity))) < 1e-3


def _thickness_limit(structure: dict[str, Any] | None) -> float:
    """The edge-on thickness limit of a 20 to 24 px ringlet carrying ``structure``."""
    feature = _ringlet(20.0, 4.0, 1.0)
    if structure is not None:
        feature['structure'] = structure
    system = typed_ring_system(_system([feature], b_obs=0.0, thickness_km=6.0))
    return ring_thickness_inclinations(system, km_per_pixel=1.0).features[0]


def test_an_outward_kink_raises_the_edge_on_radius_the_thickness_limit_reads() -> None:
    """A 10 px outward kink reaches 34 px, so the limit is the plain one times 24 / 34."""
    kink = {'lam_deg': 90.0, 'fwhm_deg': 30.0, 'amp_px': 10.0}
    plain = _thickness_limit(None)
    kinked = _thickness_limit({'kinks': [kink]})
    assert kinked == pytest.approx(plain * 24.0 / 34.0, rel=1e-12)


def test_an_inward_kink_leaves_the_edge_on_thickness_limit_unchanged() -> None:
    """A kink that moves the edges inward leaves the outermost reach at 24 px."""
    kink = {'lam_deg': 90.0, 'fwhm_deg': 30.0, 'amp_px': -3.0}
    assert _thickness_limit({'kinks': [kink]}) == _thickness_limit(None)


def test_two_narrow_kinks_at_opposite_longitudes_read_the_largest_radius_not_the_sum() -> None:
    """Kinks of 10 px at 0 and 180 degrees reach 34 px, not the sum of 44 px."""
    kinks = [
        {'lam_deg': 0.0, 'fwhm_deg': 5.0, 'amp_px': 10.0},
        {'lam_deg': 180.0, 'fwhm_deg': 5.0, 'amp_px': 10.0},
    ]
    plain = _thickness_limit(None)
    kinked = _thickness_limit({'kinks': kinks})
    assert kinked == pytest.approx(plain * 24.0 / 34.0, rel=1e-12)


def _two_thickness_maps(inner_km: float, outer_km: float) -> RingSystemMaps:
    """Two ringlets seen edge-on, 20 to 24 px and 34 to 42 px, of the given thicknesses."""
    return render_ring_mapping(
        (96, 96),
        _system(
            [
                _ringlet(20.0, 4.0, 1.0, thickness_km=inner_km),
                _ringlet(34.0, 8.0, 1.0, thickness_km=outer_km),
            ],
            b_obs=0.0,
            range_km=1.0e6,
        ),
        km_per_pixel=1.0,
        opening_deg_sun=30.0,
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
    )


def test_a_thick_feature_does_not_widen_a_thin_one() -> None:
    """Beyond the reach of an 8 km inner ringlet, a 2 km outer one is a band 2 px high."""
    assert _band_height(_two_thickness_maps(8.0, 2.0), 86) == pytest.approx(2.0, rel=5e-2)


def test_a_thick_feature_draws_its_own_thickness() -> None:
    """Over an 8 km inner ringlet the bands are taller than over a 2 km one."""
    thick = _band_height(_two_thickness_maps(8.0, 2.0), 70)
    thin = _band_height(_two_thickness_maps(2.0, 2.0), 70)
    assert thick > thin


def test_a_ringlet_without_a_thickness_inherits_the_systems() -> None:
    """Two ringlets of one thickness render as they do with that thickness on the system."""
    own = _two_thickness_maps(2.0, 2.0)
    shared = render_ring_mapping(
        (96, 96),
        _system(
            [_ringlet(20.0, 4.0, 1.0), _ringlet(34.0, 8.0, 1.0)],
            b_obs=0.0,
            thickness_km=2.0,
            range_km=1.0e6,
        ),
        km_per_pixel=1.0,
        opening_deg_sun=30.0,
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
    )
    assert bool(np.array_equal(own.intensity, shared.intensity))
    assert bool(np.array_equal(own.transmission, shared.transmission))


def _gap(a: float, width: float, tau: float, **extra: Any) -> dict[str, Any]:
    """A gap that takes ``tau`` from the material it crosses."""
    feature = _ringlet(a, width, tau, **extra)
    feature['kind'] = 'gap'
    return feature


def _gap_scene(
    sheet: dict[str, Any], gap: dict[str, Any], *, b_obs: float, **system: Any
) -> RingSystemMaps:
    """A sheet 20 to 40 px from the center with a gap across its middle, seen at ``b_obs``."""
    return render_ring_mapping(
        (96, 96),
        _system([sheet, gap], b_obs=b_obs, range_km=1.0e6, **system),
        km_per_pixel=1.0,
        opening_deg_sun=b_obs,
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
    )


def test_a_gap_clears_the_sheet_it_crosses_in_one_plane() -> None:
    """At an opening above the ribbon limit, a gap of equal depth leaves its pixels clear.

    The sheet and the gap share the system's thickness.  They are one plane, and the gap's
    depth comes off the sheet's.  The pixels outside the gap keep the sheet's depth.
    """
    maps = _gap_scene(_ringlet(30.0, 20.0, 1.0), _gap(30.0, 8.0, 1.0), b_obs=30.0, thickness_km=2.0)
    assert float(maps.transmission[48, 78]) == pytest.approx(1.0, abs=1e-9)
    assert float(maps.transmission[48, 86]) == pytest.approx(math.exp(-2.0), rel=1e-6)


def test_a_gap_of_another_thickness_clears_the_sheet_it_crosses() -> None:
    """A gap without thickness clears a sheet that has one, face-on.

    The two are drawn in different planes.  The gap takes its depth from the sheet's material
    all the same.
    """
    maps = _gap_scene(
        _ringlet(30.0, 20.0, 1.0, thickness_km=2.0),
        _gap(30.0, 8.0, 1.0, thickness_km=0.0),
        b_obs=90.0,
    )
    assert float(maps.transmission[48, 78]) == pytest.approx(1.0, abs=1e-9)
    assert float(maps.transmission[48, 86]) == pytest.approx(math.exp(-1.0), rel=1e-6)


def test_plane_groups_give_the_moonlets_to_the_thickest_plane() -> None:
    """Features group by inclination, thickest first.  The first group draws the moonlets."""
    groups = plane_groups(
        PlaneInclinations(features=(0.1, 0.3, 0.1), system=0.0),
        has_moonlets=True,
        view_sine=0.0,
        sun_sine=0.0,
    )
    assert groups == [PlaneGroup(0.3, (1,), True), PlaneGroup(0.1, (0, 2), False)]


def test_plane_groups_merge_where_the_view_and_the_sun_clear_every_floor() -> None:
    """Features of different thicknesses share a plane that is drawn above all their floors."""
    groups = plane_groups(
        PlaneInclinations(features=(0.1, 0.3, 0.1), system=0.0),
        has_moonlets=True,
        view_sine=0.9,
        sun_sine=0.9,
    )
    assert groups == [PlaneGroup(0.3, (0, 1, 2), True)]


def test_plane_groups_merge_a_zero_and_a_positive_thickness_that_draw_alike() -> None:
    """A thin feature and a zero-thickness one draw alike where the view and Sun are high."""
    groups = plane_groups(
        PlaneInclinations(features=(0.0, 1.0 / 68.0), system=0.0),
        has_moonlets=False,
        view_sine=math.sin(math.radians(60.0)),
        sun_sine=math.sin(math.radians(30.0)),
    )
    assert groups == [PlaneGroup(1.0 / 68.0, (0, 1), False)]


def test_plane_groups_keep_a_zero_thickness_feature_apart_at_the_edge_on_view() -> None:
    """Seen exactly edge-on, a positive thickness is a visible rim and zero thickness is not."""
    groups = plane_groups(
        PlaneInclinations(features=(0.0, 1.0 / 68.0), system=0.0),
        has_moonlets=False,
        view_sine=0.0,
        sun_sine=0.5,
    )
    assert len(groups) == 2


def test_a_gap_beside_an_invisible_edge_on_plane_does_not_stop_the_render() -> None:
    """A zero-thickness ringlet seen edge-on draws nothing, and a thicker one is still drawn."""
    maps = render_ring_mapping(
        (96, 96),
        _system(
            [
                _ringlet(20.0, 6.0, 1.0, thickness_km=0.0),
                _ringlet(34.0, 6.0, 1.0, thickness_km=2.0),
                _gap(34.0, 2.0, 0.5),
            ],
            b_obs=0.0,
            range_km=1.0e6,
        ),
        km_per_pixel=1.0,
        opening_deg_sun=30.0,
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
    )
    assert float(np.max(maps.intensity)) > 0.0


def test_a_gap_is_taken_once_from_bands_of_different_thicknesses() -> None:
    """A gap crossing two coincident bands, face-on, takes its depth from their sum once."""
    maps = render_ring_mapping(
        (96, 96),
        _system(
            [
                _ringlet(30.0, 20.0, 1.0, thickness_km=4.0),
                _ringlet(30.0, 20.0, 1.0, thickness_km=2.0),
                _gap(30.0, 8.0, 1.0, thickness_km=2.0),
            ],
            b_obs=90.0,
            range_km=1.0e6,
        ),
        km_per_pixel=1.0,
        opening_deg_sun=90.0,
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
    )
    assert float(maps.transmission[48, 78]) == pytest.approx(math.exp(-1.0), rel=1e-6)


def test_a_gap_is_shared_among_planes_of_different_effective_geometry() -> None:
    """A gap crossing two coincident bands in separate planes takes its depth once between them.

    Seen at 2 degrees, the bands of 8 km and 4 km are drawn at the elevations 0.08 and 0.04,
    which makes them two planes.  Each plane carries half the optical depth under the gap and
    gives up half of the gap's depth.
    """
    maps = render_ring_mapping(
        (96, 96),
        _system(
            [
                _ringlet(30.0, 20.0, 0.1, thickness_km=8.0),
                _ringlet(30.0, 20.0, 0.1, thickness_km=4.0),
                _gap(30.0, 8.0, 0.1),
            ],
            b_obs=2.0,
            range_km=1.0e6,
        ),
        km_per_pixel=1.0,
        opening_deg_sun=2.0,
        center_v=48.5,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
    )
    expected = math.exp(-0.05 / 0.08 - 0.05 / 0.04)
    assert float(maps.transmission[48, 82]) == pytest.approx(expected, rel=1e-6)


def test_a_ray_inside_only_the_eccentric_boundary_has_a_span() -> None:
    """A ray that passes outside the mean circle still crosses where the boundary bulges.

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
    assert float(start[0]) < float(end[0])
    for t in (float(start[0]), float(end[0])):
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
    assert float(start[0]) > float(end[0])


def test_plane_groups_of_a_system_without_features_is_one_plane() -> None:
    """A system without features is one plane at its own inclination, with its moonlets."""
    groups = plane_groups(
        PlaneInclinations(features=(), system=0.2), has_moonlets=True, view_sine=0.0, sun_sine=0.0
    )
    assert groups == [PlaneGroup(0.2, (), True)]


def test_plane_groups_of_a_system_without_features_or_moonlets_draws_none() -> None:
    """A system without features and without moonlets has one plane that draws no moonlet."""
    groups = plane_groups(
        PlaneInclinations(features=(), system=0.2), has_moonlets=False, view_sine=0.0, sun_sine=0.0
    )
    assert groups == [PlaneGroup(0.2, (), False)]


def _plane_maps(intensity: float, transmission: float, depth: float) -> RingSystemMaps:
    """A 1x1 plane's maps."""
    return RingSystemMaps(
        intensity=np.full((1, 1), intensity),
        transmission=np.full((1, 1), transmission),
        mask=np.full((1, 1), transmission < 1.0),
        depth_km=np.full((1, 1), depth),
    )


def test_merging_with_an_empty_plane_keeps_the_other_plane() -> None:
    """A plane with a transmission of 1 leaves the other plane's intensity and depth as they are."""
    merged = system_module._merge_planes([_plane_maps(0.2, 0.5, 7.0), _plane_maps(0.0, 1.0, 9.0)])
    assert float(merged.intensity[0, 0]) == pytest.approx(0.2)
    assert float(merged.transmission[0, 0]) == pytest.approx(0.5)
    assert merged.depth_km is not None
    assert float(merged.depth_km[0, 0]) == 7.0


def test_merging_two_planes_multiplies_transmission_and_stays_under_the_sum() -> None:
    """Two covering planes multiply their transmissions and emit less than the sum."""
    merged = system_module._merge_planes([_plane_maps(0.2, 0.5, 7.0), _plane_maps(0.1, 0.5, 9.0)])
    assert float(merged.transmission[0, 0]) == pytest.approx(0.25)
    assert float(merged.intensity[0, 0]) == pytest.approx(0.3 * 0.75 / 1.0)


@pytest.mark.parametrize('bright_first', [True, False], ids=['bright-first', 'bright-last'])
def test_merging_three_planes_does_not_depend_on_their_order(bright_first: bool) -> None:
    """Three planes of transmission 0.5, one emitting 0.6, give 0.6 * (1 - 0.125) / 1.5."""
    planes = [_plane_maps(0.6, 0.5, 1.0), _plane_maps(0.0, 0.5, 2.0), _plane_maps(0.0, 0.5, 3.0)]
    merged = system_module._merge_planes(planes if bright_first else planes[::-1])
    assert float(merged.intensity[0, 0]) == pytest.approx(0.35)


def test_merged_depth_is_that_of_the_most_opaque_single_plane() -> None:
    """Of transmissions 0.6, 0.6, and 0.5, the third is the most opaque plane."""
    merged = system_module._merge_planes(
        [_plane_maps(0.1, 0.6, 1.0), _plane_maps(0.1, 0.6, 2.0), _plane_maps(0.1, 0.5, 3.0)]
    )
    assert merged.depth_km is not None
    assert float(merged.depth_km[0, 0]) == 3.0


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


def _grazing_maps(opening_deg_sun: float = 0.0) -> render_module.RingSystemMaps:
    """A ringlet of optical depth 2 and thickness 0.1 at B = 45, the Sun in the plane by default."""
    return render_ring_mapping(
        (64, 64),
        _system([_ringlet(20.0, 8.0, 2.0)], b_obs=45.0, thickness_km=0.1),
        opening_deg_sun=opening_deg_sun,
        center_v=32.0,
        center_u=32.0,
        node_deg=0.0,
        grid=RenderGrid((64, 64)),
    )


def test_sun_in_the_ring_plane_draws_a_nearly_invisible_plane() -> None:
    """With the Sun in the ring plane, the rings emit under 1/100 of what they do at 20 degrees."""
    in_plane = float(np.max(_grazing_maps().intensity))
    lit = float(np.max(_grazing_maps(20.0).intensity))
    assert in_plane < 1.0e-2 * lit


def test_sun_in_the_ring_plane_still_draws_the_rings() -> None:
    """With the Sun in the ring plane, the rings are lit by their rim, not erased."""
    assert float(np.max(_grazing_maps().intensity)) > 0.0


def test_sun_in_the_ring_plane_leaves_the_rings_dimming_the_background() -> None:
    """With the Sun in the ring plane, a star behind the ringlet keeps exp(-2 / sin 45)."""
    transmission = _grazing_maps().transmission
    expected = math.exp(-2.0 / math.sin(math.radians(45.0)))
    assert float(np.min(transmission)) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize('distance', [None, 60.0], ids=['orthographic', 'perspective'])
@pytest.mark.parametrize('kind', ['ringlet', 'ramp'])
def test_sun_in_the_ring_plane_around_a_planet_renders_finite_dark_rings(
    kind: str, distance: float | None
) -> None:
    """A planet's rings lit edge-on emit almost nothing, stay finite, and dim the background.

    The Sun at illumination 180 and phase 30 lies in the plane of rings seen from 30
    degrees, and the perspective view's horizon pixels have an infinite radius.
    """
    feature = _ringlet(20.0, 8.0, 2.0) if kind == 'ringlet' else _SLANT_RAMP
    projection = RingProjection(30.0, 0.0, distance=distance)
    maps = render_ring_mapping(
        (96, 96),
        _system([feature]),
        center_v=48.0,
        center_u=48.0,
        projection=projection,
        illumination_angle_deg=180.0,
        phase_angle_deg=30.0,
        planet=_SHADOW_PLANET,
    )
    assert bool(np.all(np.isfinite(maps.intensity)))
    assert bool(np.all(np.isfinite(maps.transmission)))
    assert float(np.max(maps.intensity)) < 1.0e-2
    assert float(np.min(maps.transmission)) < 0.1


def _edge_on_planet_maps() -> render_module.RingSystemMaps:
    """A ringlet from 30 to 34 px seen edge-on around a 20 px sphere, the Sun 30 deg
    above the ring plane."""
    return render_ring_mapping(
        (96, 96),
        _system([_ringlet(30.0, 4.0, 1.0)], b_obs=0.0),
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        illumination_angle_deg=0.0,
        phase_angle_deg=30.0,
        planet=RingPlanet(
            name='P', shape=Spheroid(equatorial_radius=20.0, polar_radius=20.0), albedo=0.0
        ),
    )


def test_edge_on_rings_still_shadow_their_planet() -> None:
    """Rings seen exactly edge-on still take sunlight from part of the planet's face.

    The Sun stands above the ring plane, toward the top of the frame, so a point on the
    southern face sends its ray up through the ringlet.
    """
    caster = _edge_on_planet_maps().shadow_caster
    assert caster is not None
    dv, du = np.mgrid[-20:21, -20:21].astype(np.float64)
    assert float(np.min(caster.transmission(dv, du))) < 0.5


def _shadow_maps(planet: RingPlanet | None) -> render_module.RingSystemMaps:
    """A ringlet from radius 20 to 36 at B = 30, lit from +u at phase 60 degrees.

    The Sun stands 14.5 degrees above the ring plane, at ring longitude -26.6 degrees,
    so the anti-Sun direction is ring longitude 153.4 degrees.
    """
    return render_ring_mapping(
        (96, 96),
        _system([_ringlet(20.0, 16.0, 1.0)], b_obs=30.0),
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        illumination_angle_deg=90.0,
        phase_angle_deg=60.0,
        planet=planet,
    )


_SHADOW_PLANET = RingPlanet(
    name='SATURN', shape=Spheroid(equatorial_radius=12.0, polar_radius=11.0), albedo=0.0
)


def test_the_planet_shadow_darkens_the_rings_on_the_anti_sun_side() -> None:
    """A ring pixel on the anti-Sun line, well inside the shadow, receives no sunlight.

    At radius 28 and ring longitude 153.4 degrees the pixel lies at (dv, du) = (-6.3, -25.0)
    from the center, 12 px from the shadow's edges on either side.
    """
    lit = _shadow_maps(None)
    shadowed = _shadow_maps(_SHADOW_PLANET)
    assert float(lit.intensity[41, 22]) > 0.0
    assert float(shadowed.intensity[41, 22]) == 0.0


def test_the_planet_shadow_leaves_the_sunward_side_lit() -> None:
    """A ring pixel on the Sun line, on the side of the planet facing the Sun, keeps its
    brightness."""
    lit = _shadow_maps(None)
    shadowed = _shadow_maps(_SHADOW_PLANET)
    assert float(shadowed.intensity[54, 73]) == float(lit.intensity[54, 73])


def test_the_planet_shadow_leaves_the_transmission_alone() -> None:
    """The shadow takes sunlight and leaves the optical depth as it is, so the rings hide
    the scene behind them as much inside the shadow as outside it."""
    lit = _shadow_maps(None)
    shadowed = _shadow_maps(_SHADOW_PLANET)
    np.testing.assert_array_equal(shadowed.transmission, lit.transmission)


def _moonlet_maps(planet: RingPlanet | None) -> render_module.RingSystemMaps:
    """A moonlet and no ring features, on the anti-Sun line of :func:`_shadow_maps`."""
    moonlet = {'a_px': 28.0, 'lam_deg': 153.4, 'amplitude': 1.0}
    return render_ring_mapping(
        (96, 96),
        _system([], b_obs=30.0, moonlets=[moonlet]),
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        illumination_angle_deg=90.0,
        phase_angle_deg=60.0,
        planet=planet,
    )


def test_a_moonlet_only_system_casts_no_shadow_on_its_planet() -> None:
    """A planet with moonlets and no ring features gets no shadow from its rings."""
    assert _moonlet_maps(_SHADOW_PLANET).shadow_caster is None


def test_the_planet_shadow_darkens_a_moonlet_in_it() -> None:
    """A moonlet in the planet's shadow, in a system of no features, receives no sunlight."""
    assert float(np.max(_moonlet_maps(None).intensity)) > 0.0
    assert float(np.max(_moonlet_maps(_SHADOW_PLANET).intensity)) == 0.0


# ---------------------------------------------------------------------------
# Pipeline compositing
# ---------------------------------------------------------------------------


def _scene(**extra: Any) -> dict[str, Any]:
    """A minimal noiseless 96x96 scene."""
    return validate_sim_params(frame_scene(size=96, seed=3, exposure_sec=1.0, **extra))


def _body_at_center(range_km: float) -> dict[str, Any]:
    return disc_body(48.0, 48.0, 15.0, name='DISC', range_km=range_km)


def _signal_after_radiance(scene: dict[str, Any]) -> NDArrayFloatType:
    """Run only the radiance stage and return its signal plane."""
    frame = stage_frame(scene)
    compose_scene_radiance(frame)
    return frame.signal


@pytest.mark.usefixtures('single_scattering')
def test_near_arm_composites_in_front_far_arm_behind() -> None:
    """The pinned depth configuration composites against a co-ranged body.

    B = 30, node = 0: the near arm (positive dv) crosses in front of a body
    at the ring center's range, the far arm (negative dv) passes behind it.
    """
    ring_system = _system([_ringlet(18.0, 10.0, 1.0)], b_obs=30.0, range_km=1.0e6)
    img = _signal_after_radiance(_scene(bodies=[_body_at_center(1.0e6)], ring_system=ring_system))
    body_img = _signal_after_radiance(_scene(bodies=[_body_at_center(1.0e6)]))
    # At du ~ 0 the band spans ring-plane radii 18-28, which project to
    # |dv| in 9-14 at B = 30; probe one full-coverage pixel inside each arm
    # (pixel row 59 sits at dv = +11.5, ring radius ~23, mid-band).
    near_v, far_v = 59, 37
    # The ring is drawn in perspective: the Sun's cosine is sin B, the viewing cosine is
    # that of the pixel's ray.
    mu0 = math.sin(math.radians(30.0))
    mu = ring_view_mu(near_v + 0.5, 48.5, center_v=48.0, center_u=48.0, opening_deg_obs=30.0)
    factor = mu0 / (mu0 + mu) * (1.0 - math.exp(-1.0 * (1.0 / mu0 + 1.0 / mu)))
    intensity = (
        DEFAULT_RING_ALBEDO / 4.0 * power_law_phase(DEFAULT_RING_PHASE_POWER_INDEX, 0.0) * factor
    )
    transmission = math.exp(-1.0 / mu)
    expected_near = intensity + transmission * body_img[near_v, 48]
    assert img[near_v, 48] == pytest.approx(expected_near, rel=1e-9)
    assert img[far_v, 48] == pytest.approx(body_img[far_v, 48], rel=1e-12)
    assert body_img[far_v, 48] > 0.0


def _point_e_after_radiance(scene: dict[str, Any]) -> NDArrayFloatType:
    """Run only the radiance stage and return its point-source plane."""
    frame = stage_frame(scene)
    compose_scene_radiance(frame)
    return frame.point_e


def test_star_behind_tau2_ring_attenuates_by_exp_minus_4() -> None:
    """A star behind the B ring (tau = 2) at B = 30 loses > 98% of its flux."""
    star = star_entry(59.5, 48.5, 6.0)
    ring_system = _system([_ringlet(15.0, 14.0, 2.0)], b_obs=30.0)
    with_ring = _point_e_after_radiance(_scene(stars=[star], ring_system=ring_system))
    without = _point_e_after_radiance(_scene(stars=[star]))
    region = np.s_[56:64, 45:53]
    ratio = float(with_ring[region].sum() / without[region].sum())
    assert ratio == pytest.approx(math.exp(-2.0 / math.sin(math.radians(30.0))), rel=1e-9)
    assert ratio < 0.02


def test_gap_reveals_the_background_star() -> None:
    """A gap carved into a sheet lets the background through unattenuated."""
    star = star_entry(59.5, 48.5, 6.0)
    sheet = _ringlet(5.0, 35.0, 2.0)
    gap = dict(_ringlet(18.0, 10.0, 2.0), kind='gap')
    with_gap = _point_e_after_radiance(
        _scene(stars=[star], ring_system=_system([sheet, gap], b_obs=30.0))
    )
    without_ring = _point_e_after_radiance(_scene(stars=[star]))
    region = np.s_[56:64, 45:53]
    # The star deposit sits behind the gap interior (ring radii ~23-25,
    # inside 18-28), where the sheet's tau is fully suppressed.
    assert float(with_gap[region].sum()) == pytest.approx(
        float(without_ring[region].sum()), rel=1e-9
    )


def test_gap_reveals_the_body_behind_the_sheet() -> None:
    """The signal path too: a gap over a body shows the body through it."""
    ring_system = _system(
        [_ringlet(5.0, 35.0, 2.0), dict(_ringlet(18.0, 10.0, 2.0), kind='gap')],
        b_obs=30.0,
        range_km=9.0e5,
    )
    img = _signal_after_radiance(_scene(bodies=[_body_at_center(1.0e6)], ring_system=ring_system))
    body_img = _signal_after_radiance(_scene(bodies=[_body_at_center(1.0e6)]))
    # dv = +11.5, du ~ 0 (ring radius ~23) sits mid-gap: full transmission,
    # zero emission, so the body shows through exactly.
    assert img[59, 48] == pytest.approx(body_img[59, 48], rel=1e-12)
    assert body_img[59, 48] > 0.0
    # dv = +6.5 (ring radius ~13) sits on the sheet in front of the body.
    assert img[54, 48] != pytest.approx(body_img[54, 48])


def test_star_behind_an_opaque_body_vanishes() -> None:
    """A lit body silhouette extinguishes the point sources behind it."""
    star = star_entry(48.5, 48.5, 6.0)
    with_body = _point_e_after_radiance(_scene(stars=[star], bodies=[_body_at_center(1.0e6)]))
    without = _point_e_after_radiance(_scene(stars=[star]))
    region = np.s_[45:53, 45:53]
    assert float(without[region].sum()) > 0.0
    assert float(with_body[region].sum()) == 0.0


def test_star_clear_of_the_body_is_untouched() -> None:
    """Extinction is per pixel: a star off the silhouette keeps its flux."""
    star = star_entry(10.5, 10.5, 6.0)
    with_body = _point_e_after_radiance(_scene(stars=[star], bodies=[_body_at_center(1.0e6)]))
    without = _point_e_after_radiance(_scene(stars=[star]))
    region = np.s_[7:15, 7:15]
    assert float(with_body[region].sum()) == pytest.approx(float(without[region].sum()), rel=1e-12)


def test_ring_system_over_body_requires_both_ranges() -> None:
    """Depth ordering against a body needs range_km on both sides."""
    ring_system = _system([_ringlet(20.0, 4.0, 1.0)], b_obs=30.0)
    scene = _scene(bodies=[_body_at_center(1.0e6)], ring_system=ring_system)
    with pytest.raises(SimSceneValidationError, match=r"ring_system and body 'DISC' overlap"):
        render_scene(scene)


def test_planted_offset_translates_the_ring_system() -> None:
    """The planted pointing offset shifts the projected system rigidly."""
    ring_system = _system([_ringlet(15.0, 5.0, 1.0)], b_obs=40.0, node=25.0)
    base, _m0 = render_scene(_scene(ring_system=ring_system))
    shifted, _m1 = render_scene(_scene(ring_system=ring_system, offset_v=5.0, offset_u=-3.0))
    np.testing.assert_allclose(shifted[5:, :-3], base[: 96 - 5, 3:], atol=1e-12)


def test_oversampled_interior_matches_detector_grid_render() -> None:
    """The band interior is grid-independent; only the AA edges differ."""
    ring_system = _system([_ringlet(16.0, 10.0, 1.0)], b_obs=35.0, node=10.0)
    at_1, _m1 = render_scene(_scene(ring_system=ring_system))
    at_4, _m4 = render_scene(_scene(ring_system=ring_system, oversample=4))
    both_on = (at_1 > 0.0) & (at_4 > 0.0)
    interior = both_on & (np.abs(at_1 - at_4) < 1e-3)
    # The overwhelming majority of lit pixels agree to 1e-3; the disagreeing
    # remainder is the one-detector-pixel anti-aliased edge band.
    assert float(np.count_nonzero(interior)) / float(np.count_nonzero(both_on)) > 0.8


def test_differential_smear_layers_recompose_the_ring_system_exactly() -> None:
    """Zero-vector per-class smear reproduces the composite (exact layers)."""
    ring_system = _system([_ringlet(20.0, 4.0, 1.0)], b_obs=30.0, range_km=1.666639e08)
    common: dict[str, Any] = {
        'bodies': [_body_at_center(1.0e6)],
        'stars': [star_entry(10.5, 80.5, 6.0)],
        'ring_system': ring_system,
    }
    plain, _m0 = render_scene(_scene(**common))
    layered, _m1 = render_scene(
        _scene(**common, optics={'smear': [{'dv_px': 0.0, 'du_px': 0.0, 'object_class': 'rings'}]})
    )
    np.testing.assert_allclose(layered, plain, atol=1e-9)


def _ring_planet_scene(*, planet: bool, smear: bool) -> dict[str, Any]:
    """A planet of radius 15 px inside a ringlet at 20 to 26 px, seen from 30 degrees
    above the rings and lit from 20 degrees below them, so the rings shadow the planet's
    visible face when the ring system gives the planet."""
    illumination, phase = sun_for_ring_elevation(opening_deg_obs=30.0, opening_deg_sun=-20.0)
    body = disc_body(
        48.0,
        48.0,
        15.0,
        name='SATURN',
        range_km=1.0e6,
        sub_observer_lat_deg=30.0,
        rotation_z=180.0,
    )
    keys: dict[str, Any] = {'range_km': 1.0e6}
    if planet:
        keys['planet'] = 'SATURN'
    scene: dict[str, Any] = {
        'sun': {'illumination_angle': illumination, 'phase_angle': phase},
        'bodies': [body],
        'ring_system': _system([_ringlet(20.0, 6.0, 1.0)], b_obs=30.0, **keys),
    }
    if smear:
        scene['optics'] = {'smear': [{'dv_px': 0.0, 'du_px': 0.0, 'object_class': 'rings'}]}
    return _scene(**scene)


def test_the_ring_planet_scene_carries_the_rings_shadow() -> None:
    """Giving the ring system its planet changes the render: the rings shadow the planet."""
    shadowed, _ = render_scene(_ring_planet_scene(planet=True, smear=False))
    unshadowed, _ = render_scene(_ring_planet_scene(planet=False, smear=False))
    assert float(np.max(np.abs(shadowed - unshadowed))) > 0.0


def test_differential_smear_layers_keep_the_rings_shadow_on_the_planet() -> None:
    """A zero-vector rings smear reproduces the composite of a planet in its rings' shadow."""
    plain, _ = render_scene(_ring_planet_scene(planet=True, smear=False))
    layered, _ = render_scene(_ring_planet_scene(planet=True, smear=True))
    np.testing.assert_allclose(layered, plain, atol=1e-9)


def test_a_bounded_ringlet_leaves_the_pixels_near_the_perspective_horizon_clear() -> None:
    """Pixels whose footprint reaches past the ring center stay clear of a small ringlet.

    Seen at B = 30 degrees from 60 px, the pixel 35 rows above the ring center sees the
    plane at a radius near 17000 px, where one image pixel spans over 100000 ring-plane
    px.  Reading that scale as a local slope would put the ringlet's edges inside its
    footprint, 16950 px away from it.
    """
    shape = (96, 97)
    ringlet = _ringlet(22.0, 2.0, 1.0)
    maps = render_ring_mapping(
        shape,
        _system([ringlet]),
        center_v=48.0,
        center_u=48.5,
        projection=RingProjection(30.0, 0.0, distance=60.0),
        grid=RenderGrid(shape),
    )
    np.testing.assert_array_equal(maps.intensity[:20], 0.0)
    np.testing.assert_array_equal(maps.transmission[:20], 1.0)
    assert not maps.mask[:20].any()


@pytest.mark.parametrize('distance', [60.0, 0.1])
def test_a_tiny_ringlet_at_a_face_on_perspective_center_is_drawn(distance: float) -> None:
    """A ringlet narrower than a pixel at the ring center of a face-on view shows.

    The center pixel has a zero radius and a unit scale, so its footprint is short and
    the horizon exclusion leaves it alone.
    """
    shape = (21, 21)
    maps = render_ring_mapping(
        shape,
        _system([_ringlet(0.1, 0.2, 1.0)]),
        center_v=10.5,
        center_u=10.5,
        projection=RingProjection(90.0, 0.0, distance=distance),
        grid=RenderGrid(shape),
    )
    assert float(maps.intensity.max()) > 0.0


# A perspective view at B = 30 degrees from 300 px, the ring center on the optical axis
# at the center of a 96 px frame.  Across the frame the lines of sight meet the ring
# plane at cosines from 0.35 to 0.63, where one value, 0.5, would put the transmission
# of a tau = 1 ringlet up to 0.037 off.
_SLANT_B = 30.0
_SLANT_DISTANCE = 300.0
_SLANT_SHAPE = (96, 96)
# A ramp whose optical depth rises from 0 at radius 10 to 2 at radius 40, where it
# steps back to 0.
_SLANT_RAMP: dict[str, Any] = {
    'kind': 'ramp',
    'tau': 2.0,
    'width_px': 30.0,
    'side': 'out',
    'orbit': {'a_px': 10.0, 'ae_px': 0.0, 'long_peri_deg': 0.0, 'rate_peri_deg_per_day': 0.0},
}


@dataclass(frozen=True)
class _SlantView:
    """A perspective view's ring-plane coordinates and viewing cosines, per pixel.

    Parameters:
        r: The ring-plane radius each pixel center sees.
        scale: The radial scale there.
        mu: The cosine of the angle between each pixel's line of sight and the ring
            plane's normal, from the camera's position written out here.
    """

    r: NDArrayFloatType
    scale: NDArrayFloatType
    mu: NDArrayFloatType


def _slant_view() -> _SlantView:
    """The slant test view, with each pixel's cosine found from the camera's position.

    With the ring center on the optical axis and the line of nodes along ``+u``, the
    camera sits at ``(0, -D cos(B), D sin(B))`` in the ring-plane frame, so a ring-plane
    point ``(x, y, 0)`` sees it at the cosine ``D sin(B) / |(x, y, 0) - camera|``.
    """
    view = RingProjection(_SLANT_B, 0.0, distance=_SLANT_DISTANCE)
    coords = np.arange(96, dtype=np.float64) + 0.5 - 48.0
    dv, du = np.meshgrid(coords, coords, indexing='ij')
    r, _lam, x, y = ring_plane_from_sky(dv, du, projection=view)
    b = math.radians(_SLANT_B)
    height = _SLANT_DISTANCE * math.sin(b)
    reach = np.sqrt(x**2 + (y + _SLANT_DISTANCE * math.cos(b)) ** 2 + height**2)
    return _SlantView(r=r, scale=ring_radial_scale(r, x, y, projection=view), mu=height / reach)


def _render_slant(feature: dict[str, Any]) -> RingSystemMaps:
    """Render one feature in the slant test view, lit from B_sun = 30 degrees."""
    return render_ring_mapping(
        _SLANT_SHAPE,
        _system([feature], b_obs=_SLANT_B),
        center_v=48.0,
        center_u=48.0,
        projection=RingProjection(_SLANT_B, 0.0, distance=_SLANT_DISTANCE),
        opening_deg_sun=30.0,
        grid=RenderGrid(_SLANT_SHAPE),
    )


def test_a_perspective_ringlet_transmits_along_each_pixels_own_slant_path() -> None:
    """Inside a perspective ringlet each pixel passes ``exp(-tau / mu)`` at its own mu.

    A pixel whose footprint lies wholly inside the band is evaluated at its center.
    """
    view = _slant_view()
    tau = 1.0
    maps = _render_slant(_ringlet(8.0, 36.0, tau))
    inside = (view.r - 8.0 > view.scale) & (44.0 - view.r > view.scale)
    np.testing.assert_allclose(
        maps.transmission[inside], np.exp(-tau / view.mu[inside]), rtol=1e-12, atol=0.0
    )


@pytest.mark.usefixtures('single_scattering')
def test_a_perspective_ringlet_emits_at_each_pixels_own_viewing_cosine() -> None:
    """Inside a perspective ringlet each pixel emits the lit closed form at its own mu."""
    view = _slant_view()
    tau = 1.0
    maps = _render_slant(_ringlet(8.0, 36.0, tau))
    inside = (view.r - 8.0 > view.scale) & (44.0 - view.r > view.scale)
    mu = view.mu[inside]
    mu0 = math.sin(math.radians(30.0))
    ap = DEFAULT_RING_ALBEDO / 4.0 * power_law_phase(DEFAULT_RING_PHASE_POWER_INDEX, 0.0)
    expected = ap * mu0 / (mu0 + mu) * (1.0 - np.exp(-tau * (1.0 / mu0 + 1.0 / mu)))
    np.testing.assert_allclose(maps.intensity[inside], expected, rtol=1e-12, atol=0.0)


def test_a_perspective_edge_pixel_transmits_along_its_own_slant_path() -> None:
    """A pixel the ringlet's inner edge cuts mixes its own ``exp(-tau / mu)`` by coverage.

    The footprint runs one pixel radially, so the edge at radius 8 leaves the fraction
    ``0.5 - (8 - r) / scale`` of it in the band.  Near the ring center the radius curves
    across some pixels, which are left out.
    """
    view = _slant_view()
    tau = 1.0
    maps = _render_slant(_ringlet(8.0, 36.0, tau))
    offset = (8.0 - view.r) / view.scale
    cut = np.abs(offset) < 0.45
    # A pixel whose radius curves across it takes the distribution of radius over its
    # square instead, so the straight footprint's coverage applies to the others.
    flat = np.flatnonzero(cut)
    curved = find_curved_pixels(view.r, view.scale, flat, np.full(flat.size, 36.0))
    cut.flat[curved.pixels] = False
    coverage = 0.5 - offset[cut]
    expected = coverage * np.exp(-tau / view.mu[cut]) + (1.0 - coverage)
    np.testing.assert_allclose(maps.transmission[cut], expected, rtol=1e-12, atol=0.0)


def test_a_perspective_ramp_transmits_along_each_pixels_own_slant_path() -> None:
    """Across a perspective ramp each pixel passes the footprint mean at its own mu.

    The ramp's optical depth rises from 0 at radius 10 to 2 at radius 40, linearly
    across each footprint; the mean of ``exp(-tau / mu)`` along it is sampled densely.
    Pixels whose radius curves across them are left out.
    """
    view = _slant_view()
    maps = _render_slant(_SLANT_RAMP)
    inside = (view.r - 10.0 > view.scale) & (40.0 - view.r > view.scale)
    # A pixel whose radius curves across it takes the distribution of radius over its
    # square instead, so the straight footprint's mean applies to the others.
    flat = np.flatnonzero(inside)
    curved = find_curved_pixels(view.r, view.scale, flat, np.full(flat.size, 30.0))
    inside.flat[curved.pixels] = False
    steps = (np.arange(2001) + 0.5) / 2001 - 0.5
    radius = view.r[inside][:, np.newaxis] + steps * view.scale[inside][:, np.newaxis]
    tau = 2.0 * (radius - 10.0) / 30.0
    expected = np.mean(np.exp(-tau / view.mu[inside][:, np.newaxis]), axis=1)
    np.testing.assert_allclose(maps.transmission[inside], expected, rtol=1e-6, atol=0.0)


def test_a_perspective_ramp_step_pixel_transmits_along_its_own_slant_path() -> None:
    """A pixel the ramp's outer step cuts passes its own mean on each side of the step.

    Inside the step the optical depth rises with the ramp; beyond it the footprint
    passes everything.  Each side is sampled densely and weighted by its length.
    """
    view = _slant_view()
    maps = _render_slant(_SLANT_RAMP)
    step = (40.0 - view.r) / view.scale
    cut = np.abs(step) < 0.45
    inner_length = step[cut] + 0.5
    samples = (np.arange(2001) + 0.5) / 2001
    along = -0.5 + samples * inner_length[:, np.newaxis]
    radius = view.r[cut][:, np.newaxis] + along * view.scale[cut][:, np.newaxis]
    tau = 2.0 * (radius - 10.0) / 30.0
    inner = np.mean(np.exp(-tau / view.mu[cut][:, np.newaxis]), axis=1)
    expected = inner_length * inner + (1.0 - inner_length)
    np.testing.assert_allclose(maps.transmission[cut], expected, rtol=1e-6, atol=0.0)


_PERSPECTIVE_ORBIT = {'a_px': 0.5, 'ae_px': 0.0, 'long_peri_deg': 0.0, 'rate_peri_deg_per_day': 0.0}


def test_a_perspective_pixel_whose_square_holds_the_ring_center_edge_keeps_the_crossing() -> None:
    """An inward edge at 0.5 px crosses a pixel beside a perspective ring center.

    The view is B = 30 degrees from 3 px, with the ring center on the edge of the pixel
    below the center row.  The neighbor model of the pixel's squared radius has a smallest
    radius of 0.767 px, while the square reaches the ring center, so its span would leave
    the edge out and the pixel would render empty.  The pixel keeps the straight footprint,
    which crosses the edge.  A 300 by 300 average of the pixel's square gives the
    reference (measured: 0.7664 against 0.7408 rendered, and 1.0 before).
    """
    tau = 2.0
    view = RingProjection(30.0, 0.0, distance=3.0)
    edge = {'kind': 'edge', 'tau': tau, 'side': 'in', 'orbit': _PERSPECTIVE_ORBIT}
    center_v, center_u = 2.0, 2.5
    system = ring_system_block(center_v, center_u, [edge], opening_deg_obs=30.0, node_deg=0.0)
    maps = render_ring_mapping(
        (5, 5), system, center_v=center_v, center_u=center_u, projection=view
    )
    samples = (np.arange(300) + 0.5) / 300
    v, u = np.meshgrid(2 + samples, 2 + samples, indexing='ij')
    r, _lam, x, y = ring_plane_from_sky(v - center_v, u - center_u, projection=view)
    covered = np.where(r <= 0.5, tau, 0.0)
    expected = float(np.mean(np.exp(-covered / ring_view_cosine(x, y, projection=view))))
    assert maps.transmission[2, 2] == pytest.approx(expected, abs=0.03)


def test_a_perspective_pixel_whose_model_reaches_past_its_candidates_is_straight() -> None:
    """A pixel whose modeled square holds radii its true square does not stays straight.

    The view is B = 30 degrees at node 60 degrees from 4 px, and the pixel is (2, 2) of a
    5 by 5 grid centered on (1.5, 1.5).  The neighbor model puts the square's smallest
    radius at 1.128 px, where the true smallest is 1.068 px (measured over 200 by 200
    points), so a boundary at 1.18 px lies in the square but beyond the model's span.
    """
    view = RingProjection(30.0, 60.0, distance=4.0)
    center = 1.5
    r, _lam, scale, _xy = render_module._ring_plane_grid(
        (5, 5), center_v=center, center_u=center, projection=view, with_xy=False
    )
    curved = find_curved_pixels(
        r,
        scale,
        np.array([12]),
        np.array([np.inf]),
        exact_radius=render_module._exact_radius_of(center, center, view),
    )
    assert 12 not in curved.pixels


def _propeller_scene(*, propeller: dict[str, float] | None) -> RingSystemMaps:
    """A thin ringlet under a moonlet, with a thick ringlet inside it, seen at 60 degrees.

    The Sun is 2 degrees above the plane, below the floor of the thicker ringlet and above
    that of the thinner, so the two ringlets are drawn as two planes.
    """
    moonlet: dict[str, Any] = {
        'a_px': 34.0,
        'lam_deg': 0.0,
        'amplitude': 0.0,
        'radius_px': 0.5,
    }
    if propeller is not None:
        moonlet['propeller'] = propeller
    return render_ring_mapping(
        (96, 96),
        _system(
            [
                _ringlet(20.0, 4.0, 1.0, thickness_km=8.0),
                _ringlet(34.0, 8.0, 1.0, thickness_km=2.0),
            ],
            b_obs=60.0,
            range_km=1.0e6,
            moonlets=[moonlet],
        ),
        km_per_pixel=1.0,
        opening_deg_sun=2.0,
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
    )


def test_a_propeller_changes_the_optical_depth_of_a_thinner_plane() -> None:
    """A moonlet orbiting in a thin ringlet stirs it though a thicker plane draws the moonlet."""
    groups = plane_groups(
        PlaneInclinations(features=(8.0 / 76.0, 2.0 / 76.0), system=0.0),
        has_moonlets=True,
        view_sine=math.sin(math.radians(60.0)),
        sun_sine=math.sin(math.radians(2.0)),
    )
    assert len(groups) == 2
    stirred = _propeller_scene(propeller={'length_deg': 40.0, 'width_px': 3.0, 'contrast': -0.9})
    bare = _propeller_scene(propeller=None)
    assert float(np.max(np.abs(stirred.transmission - bare.transmission))) > 0.1


def test_each_plane_is_released_before_the_next_is_rendered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The planes of a system are merged as they are drawn, not held until all are drawn."""
    real = system_module.render_plane
    refs: list[weakref.ref[RingSystemMaps]] = []
    held_at_call: list[int] = []

    def spy(*args: Any, **kwargs: Any) -> RingSystemMaps:
        """Count the earlier planes that are still alive, then draw this one."""
        gc.collect()
        held_at_call.append(sum(ref() is not None for ref in refs))
        maps = real(*args, **kwargs)
        refs.append(weakref.ref(maps))
        return maps

    monkeypatch.setattr(system_module, 'render_plane', spy)
    _propeller_scene(propeller=None)
    assert len(held_at_call) == 2
    assert held_at_call[1] == 0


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
    original = ribbon_module.feature_ribbon

    def spy(*args: Any, **kwargs: Any) -> Any:
        """Record the call, then draw the ribbon."""
        drawn.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(system_module, 'feature_ribbon', spy)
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


def test_an_orthographic_ribbon_end_counts_only_the_rays_that_have_a_chord() -> None:
    """A pixel just beyond the ribbon's end, reached by one of its four rays, is partly covered.

    The pixel center is 0.125 px past the ribbon's outer radius.  Only the ray 0.25 px nearer
    the center crosses the ribbon.  The other three have no chord, and their window does not
    cover the rows of the pixel, so the pixel is not nearly opaque.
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
    assert float(np.max(1.0 - maps.transmission[:, 73])) < 0.3


def _edge_on_propeller_ringlet(*, propeller: dict[str, float] | None) -> RingSystemMaps:
    """A thick ringlet seen edge-on, which is a ribbon, with a moonlet inside its band."""
    moonlet: dict[str, Any] = {'a_px': 34.0, 'lam_deg': 0.0, 'amplitude': 0.0, 'radius_px': 0.5}
    if propeller is not None:
        moonlet['propeller'] = propeller
    return render_ring_mapping(
        (96, 96),
        _system(
            [_ringlet(34.0, 8.0, 1.0, thickness_km=4.0)],
            b_obs=0.0,
            range_km=1.0e6,
            moonlets=[moonlet],
        ),
        km_per_pixel=1.0,
        opening_deg_sun=30.0,
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
    )


def test_a_ringlet_crossed_by_a_propeller_is_drawn_as_a_plane_that_shows_it() -> None:
    """A propeller in a thick ringlet's band changes its optical depth, which a ribbon cannot."""
    stirred = _edge_on_propeller_ringlet(
        propeller={'length_deg': 40.0, 'width_px': 3.0, 'contrast': -0.9}
    )
    bare = _edge_on_propeller_ringlet(propeller=None)
    assert float(np.max(np.abs(stirred.transmission - bare.transmission))) > 0.05
