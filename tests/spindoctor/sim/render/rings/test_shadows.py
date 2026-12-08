"""Tests for the shadows between a ring system and its planet."""

import math
from typing import Any

import numpy as np
import pytest
from tests.spindoctor.sim.scenes import render_ring_mapping, ring_system_block

from spindoctor.sim.render.rings import shadows as shadows_module
from spindoctor.sim.render.rings.shadows import (
    RingPlanet,
    RingShadowCaster,
    RingSun,
    Spheroid,
    footprint_sun_transmission,
    planet_shadow_function,
    planet_shadow_lit_fraction,
    ring_frame,
    ring_sun,
    spheroid_sky_points,
    sun_direction,
    sun_for_ring_elevation,
)
from spindoctor.sim.shared.ring_projection import (
    RingProjection,
    ring_plane_from_sky,
    ring_sight_rays,
)

# Saturn's equatorial and polar radii, in km.
_SATURN_RE = 60268.0
_SATURN_RP = 54364.0
_SPHERE = Spheroid(equatorial_radius=_SATURN_RE, polar_radius=_SATURN_RE)
_OBLATE = Spheroid(equatorial_radius=_SATURN_RE, polar_radius=_SATURN_RP)


def _in_plane_sun(longitude: float) -> RingSun:
    """A Sun in the ring plane at a ring longitude, in radians."""
    return RingSun(x=math.cos(longitude), y=math.sin(longitude), z=0.0)


@pytest.mark.parametrize('radius_km', [74500.0, 137000.0])
def test_shadow_edge_lies_asin_r_over_r_from_the_anti_sun_direction(radius_km: float) -> None:
    """With the Sun in the ring plane, a sphere's shadow edge is asin(R/r) from anti-Sun."""
    sun_longitude = 1.0
    edge = sun_longitude + math.pi + math.asin(_SATURN_RE / radius_km)
    value = planet_shadow_function(
        np.array([radius_km]), np.array([edge]), sun=_in_plane_sun(sun_longitude), planet=_SPHERE
    )
    assert abs(float(value[0])) < 1.0e-9 * _SATURN_RE**2


def test_oblate_shadow_matches_a_ray_trace_to_the_spheroid() -> None:
    """A ring-plane point is in the oblate planet's shadow exactly when its Sun ray hits it."""
    elevation = math.radians(20.0)
    sun = RingSun(x=math.cos(elevation), y=0.0, z=math.sin(elevation))
    rng = np.random.default_rng(1)
    r = rng.uniform(61000.0, 200000.0, 20000)
    lam = rng.uniform(0.0, 2.0 * math.pi, 20000)
    shadowed = planet_shadow_function(r, lam, sun=sun, planet=_OBLATE) < 0.0
    scale = np.array([1.0 / _SATURN_RE, 1.0 / _SATURN_RE, 1.0 / _SATURN_RP])
    ray = np.array([sun.x, sun.y, sun.z]) * scale
    start = np.stack([r * np.cos(lam) * scale[0], r * np.sin(lam) * scale[1], 0.0 * r])
    leading = float(ray @ ray)
    half = (start * ray[:, np.newaxis]).sum(axis=0)
    discriminant = half * half - leading * ((start * start).sum(axis=0) - 1.0)
    far_root = (-half + np.sqrt(np.maximum(discriminant, 0.0))) / leading
    hits = (discriminant > 0.0) & (far_root > 0.0)
    assert int(np.count_nonzero(shadowed != hits)) == 0


def test_oblate_shadow_tip_lies_beyond_the_spheres() -> None:
    """The oblate planet's shadow reaches its tip at Re / sqrt(1 - k) along anti-Sun."""
    elevation = math.radians(10.0)
    sun = RingSun(x=math.cos(elevation), y=0.0, z=math.sin(elevation))
    stretched = math.sin(elevation) ** 2 * (_SATURN_RE / _SATURN_RP) ** 2
    tip = _SATURN_RE / math.sqrt(stretched / (math.cos(elevation) ** 2 + stretched))
    value = planet_shadow_function(np.array([tip]), np.array([math.pi]), sun=sun, planet=_OBLATE)
    assert abs(float(value[0])) < 1.0e-9 * _SATURN_RE**2


def test_sun_behind_the_observer_stands_at_the_opening_angle() -> None:
    """At phase angle 0 the Sun's elevation above the rings is the observer's opening angle."""
    frame = ring_frame(RingProjection(23.0, 40.0))
    sun = ring_sun(sun_direction(illumination_angle_deg=77.0, phase_angle_deg=0.0), frame)
    assert sun.elevation_deg == pytest.approx(23.0, abs=1e-12)


def test_scene_sun_for_an_elevation_reaches_it() -> None:
    """The scene Sun solved for an elevation and phase angle stands at that elevation."""
    illumination, phase = sun_for_ring_elevation(
        opening_deg_obs=18.0, opening_deg_sun=-10.5, node_deg=-6.0, phase_angle_deg=35.0
    )
    frame = ring_frame(RingProjection(18.0, -6.0))
    sun = ring_sun(sun_direction(illumination_angle_deg=illumination, phase_angle_deg=phase), frame)
    assert sun.elevation_deg == pytest.approx(-10.5, abs=1e-9)


def test_scene_sun_beyond_the_largest_phase_keeps_the_elevation() -> None:
    """A phase angle past 180 less both opening angles drops to it, at the elevation.

    Seen from a ring plane opened 30 deg toward the observer, a Sun 60 deg above it
    stands at most 90 deg from the observer's direction, so phase 120 deg is out of reach.
    """
    illumination, phase = sun_for_ring_elevation(
        opening_deg_obs=30.0, opening_deg_sun=60.0, phase_angle_deg=120.0
    )
    frame = ring_frame(RingProjection(30.0, 0.0))
    sun = ring_sun(sun_direction(illumination_angle_deg=illumination, phase_angle_deg=phase), frame)
    assert phase == pytest.approx(90.0, abs=1e-12)
    assert sun.elevation_deg == pytest.approx(60.0, abs=1e-9)


def test_turning_the_scene_sun_turns_the_shadow() -> None:
    """A scene Sun turned in the image plane moves the planet's shadow to another longitude."""
    frame = ring_frame(RingProjection(20.0, 0.0))
    before = ring_sun(sun_direction(illumination_angle_deg=60.0, phase_angle_deg=40.0), frame)
    after = ring_sun(sun_direction(illumination_angle_deg=240.0, phase_angle_deg=40.0), frame)
    point = (np.array([100000.0]), np.array([before.longitude + math.pi]))
    shadowed_before = float(planet_shadow_function(*point, sun=before, planet=_SPHERE)[0]) < 0.0
    shadowed_after = float(planet_shadow_function(*point, sun=after, planet=_SPHERE)[0]) < 0.0
    assert shadowed_before != shadowed_after


def test_pixel_straddling_the_shadow_edge_is_lit_by_its_uncovered_fraction() -> None:
    """A pixel whose center lies 0.2 px inside the straight shadow edge keeps 30% of its light."""
    # The Sun in the ring plane along longitude 0, a sphere of radius 10 px, and a face-on
    # grid whose rows run along the shadow's edge at y = -10.
    sun = _in_plane_sun(0.0)
    planet = Spheroid(equatorial_radius=10.0, polar_radius=10.0)
    x = -np.arange(30.0, 36.0)[np.newaxis, :]
    y = (np.arange(5.0) - 9.8 - 2.0)[:, np.newaxis] * np.ones_like(x)
    x = x * np.ones_like(y)
    lit = planet_shadow_lit_fraction(np.hypot(x, y), np.arctan2(y, x), sun=sun, planet=planet)
    assert float(lit[2, 3]) == pytest.approx(0.3, abs=1e-6)


def test_surface_point_lies_on_the_spheroid() -> None:
    """The surface point under a line of sight lies on the oblate planet."""
    x, y, z, hit = spheroid_sky_points(
        np.array([30000.0]),
        np.array([10000.0]),
        projection=RingProjection(20.0, 30.0),
        planet=_OBLATE,
    )
    radius = (x / _SATURN_RE) ** 2 + (y / _SATURN_RE) ** 2 + (z / _SATURN_RP) ** 2
    assert bool(hit[0])
    assert float(radius[0]) == pytest.approx(1.0, abs=1e-12)


def test_surface_point_in_perspective_lies_on_the_line_from_the_camera() -> None:
    """In perspective the planet's surface point is on its pixel's line from the camera.

    The camera is 300 px from the ring center on the optical axis, 30 degrees above the
    ring plane.  A pixel's line of sight runs from the camera through the ring-plane point
    ``ring_plane_from_sky`` gives it, and the surface point seen along it lies on that
    line, not on the parallel line through the pixel that an orthographic view draws.
    """
    view = RingProjection(30.0, 0.0, distance=300.0)
    camera = np.array([0.0, -300.0 * math.cos(math.radians(30.0)), 300.0 * 0.5])
    planet = Spheroid(equatorial_radius=40.0, polar_radius=36.0)
    dv = np.array([-6.0, 3.0, 10.0])
    du = np.array([15.0, -20.0, 4.0])
    x, y, z, hit = spheroid_sky_points(dv, du, projection=view, planet=planet)
    _r, _lam, plane_x, plane_y = ring_plane_from_sky(dv, du, projection=view)
    assert hit.all()
    for i in range(3):
        along = np.array([plane_x[i], plane_y[i], 0.0]) - camera
        offset = np.array([x[i], y[i], z[i]]) - camera
        assert np.linalg.norm(np.cross(along, offset)) < 1e-9 * np.linalg.norm(along) ** 2
        assert float(np.dot(along, offset)) > 0.0
        assert float(np.dot(offset, offset)) < float(np.dot(along, along))
    on_spheroid = (x / 40.0) ** 2 + (y / 40.0) ** 2 + (z / 36.0) ** 2
    np.testing.assert_allclose(on_spheroid, 1.0, atol=1e-12)


def test_perspective_view_far_away_draws_the_orthographic_frame_and_points() -> None:
    """A camera very far away sees the planet as the orthographic view does."""
    planet = Spheroid(equatorial_radius=40.0, polar_radius=36.0)
    far = RingProjection(25.0, 30.0, distance=1.0e6)
    flat = RingProjection(25.0, 30.0)
    for far_axis, flat_axis in zip(
        (ring_frame(far).node_axis, ring_frame(far).plane_axis, ring_frame(far).pole),
        (ring_frame(flat).node_axis, ring_frame(flat).plane_axis, ring_frame(flat).pole),
        strict=True,
    ):
        np.testing.assert_allclose(far_axis, flat_axis, atol=1e-12)
    dv = np.array([-6.0, 3.0, 10.0])
    du = np.array([15.0, -20.0, 4.0])
    near_points = spheroid_sky_points(dv, du, projection=far, planet=planet)
    flat_points = spheroid_sky_points(dv, du, projection=flat, planet=planet)
    for near, plain in zip(near_points[:3], flat_points[:3], strict=True):
        np.testing.assert_allclose(near, plain, atol=5e-3)


def test_sun_behind_the_observer_stands_at_the_opening_angle_off_the_optical_axis() -> None:
    """A ring center off the optical axis leaves the Sun's phase angle measured at the center.

    With the Sun at phase angle 0 it stands at the observer's opening angle, as it does in
    the orthographic view, whatever the ring center's offset from the optical axis.
    """
    view = RingProjection(30.0, 20.0, distance=100.0, axis_dv=15.0, axis_du=-40.0)
    sun = ring_sun(
        sun_direction(illumination_angle_deg=77.0, phase_angle_deg=0.0), ring_frame(view)
    )
    assert sun.elevation_deg == pytest.approx(30.0, abs=1e-12)


def _band_planet() -> tuple[RingPlanet, dict[str, float]]:
    """A ringlet from 30 to 34 px of optical depth 0.5 around a 20 px sphere."""
    return RingPlanet(name='P', shape=Spheroid(equatorial_radius=20.0, polar_radius=20.0)), {
        'inner': 30.0,
        'outer': 34.0,
        'tau': 0.5,
    }


def _band_caster(
    *, opening_deg_obs: float, illumination: float, phase: float, **keys: Any
) -> tuple[RingShadowCaster, dict[str, float]]:
    """Render the band around its planet and return the shadow caster and the band.

    Further ``ring_system`` keys, such as ``moonlets``, go into the block.
    """
    planet, band = _band_planet()
    feature = {
        'kind': 'ringlet',
        'tau': band['tau'],
        'width_px': band['outer'] - band['inner'],
        'orbit': {'a_px': band['inner']},
    }
    maps = render_ring_mapping(
        (128, 128),
        ring_system_block(64.0, 64.0, [feature], opening_deg_obs=opening_deg_obs, **keys),
        center_v=64.0,
        center_u=64.0,
        node_deg=0.0,
        illumination_angle_deg=illumination,
        phase_angle_deg=phase,
        planet=planet,
    )
    assert maps.shadow_caster is not None
    return maps.shadow_caster, band


def _perspective_band(**keys: Any) -> tuple[RingShadowCaster, RingProjection, dict[str, float]]:
    """Render a wide band around the planet in a perspective view and return its caster.

    The camera is 90 px from the ring center, which sits 12 px right of and 6 px below the
    optical axis, so that the lines of sight over the planet differ plainly from parallel
    ones.
    """
    planet, _ = _band_planet()
    band = {'inner': 28.0, 'outer': 46.0, 'tau': 0.5}
    view = RingProjection(35.0, 20.0, distance=90.0, axis_dv=6.0, axis_du=-12.0)
    feature = {
        'kind': 'ringlet',
        'tau': band['tau'],
        'width_px': band['outer'] - band['inner'],
        'orbit': {'a_px': band['inner']},
    }
    maps = render_ring_mapping(
        (128, 128),
        ring_system_block(64.0, 64.0, [feature], opening_deg_obs=35.0, **keys),
        center_v=64.0,
        center_u=64.0,
        projection=view,
        opening_deg_sun=-20.0,
        planet=planet,
    )
    assert maps.shadow_caster is not None
    return maps.shadow_caster, view, band


def test_rings_shadow_on_the_planet_follows_perspective_lines_of_sight() -> None:
    """Each planet pixel's sunlight is that of the ring-plane point its Sun ray crosses.

    The surface point is found along the pixel's line from the camera, and the Sun's ray
    from it crosses the ring plane at a radius that is inside the band or outside it;
    the pixels clear of the band's edges are dimmed to ``exp(-tau / mu0)`` or not at all.
    """
    caster, view, band = _perspective_band()
    dv, du = np.meshgrid(np.arange(-30.0, 30.0), np.arange(-30.0, 30.0), indexing='ij')
    transmission = caster.transmission(dv, du)
    x, y, z, hit = spheroid_sky_points(dv, du, projection=view, planet=caster.planet)
    sun = caster.sun
    t = -z / sun.z
    crossing = np.hypot(x + t * sun.x, y + t * sun.y)
    # Near the limb a pixel's footprint is long and reaches the band's edges; keep the
    # pixels that face the camera.
    origin, _ = ring_sight_rays(dv, du, projection=view)
    to_camera = [origin[0] - x, origin[1] - y, origin[2] - z]
    facing = (x * to_camera[0] + y * to_camera[1] + z * to_camera[2]) / (
        20.0 * np.sqrt(sum(c * c for c in to_camera))
    )
    crosses = hit & (z * sun.z < 0.0)
    shaded = crosses & (facing > 0.6)
    inside = shaded & (crossing > band['inner'] + 3.0) & (crossing < band['outer'] - 3.0)
    clear = ~crosses | (
        (facing > 0.6) & ((crossing < band['inner'] - 3.0) | (crossing > band['outer'] + 3.0))
    )
    assert inside.sum() > 20
    assert (clear & hit).sum() > 20
    np.testing.assert_allclose(transmission[inside], math.exp(-band['tau'] / sun.mu0), rtol=1e-9)
    np.testing.assert_array_equal(transmission[clear], 1.0)


def test_planet_shadow_on_the_rings_in_perspective_leaves_every_pixel_finite() -> None:
    """A perspective view whose frame reaches the plane's horizon still renders the shadow.

    Pixels above the horizon map to an infinite radius, which the shadow's gradient must
    not turn into a missing value.
    """
    planet, band = _band_planet()
    feature = {
        'kind': 'ringlet',
        'tau': band['tau'],
        'width_px': band['outer'] - band['inner'],
        'orbit': {'a_px': band['inner']},
    }
    maps = render_ring_mapping(
        (96, 96),
        ring_system_block(48.0, 48.0, [feature], opening_deg_obs=30.0),
        center_v=48.0,
        center_u=48.0,
        projection=RingProjection(30.0, 0.0, distance=60.0),
        illumination_angle_deg=0.0,
        phase_angle_deg=40.0,
        planet=planet,
    )
    assert np.isfinite(maps.intensity).all()
    assert np.isfinite(maps.transmission).all()


def test_band_shadow_darkens_by_the_slant_transmission() -> None:
    """Sunlight crossing a ringlet of optical depth tau keeps exp(-tau / mu0) of itself."""
    caster, band = _band_caster(opening_deg_obs=30.0, illumination=180.0, phase=60.0)
    middle = 0.5 * (band['inner'] + band['outer'])
    transmission = footprint_sun_transmission(
        caster.field, np.array([middle]), np.array([1.0]), length=np.array([0.01]), mu0=0.4
    )
    assert float(transmission[0]) == pytest.approx(math.exp(-band['tau'] / 0.4), rel=1e-12)


def test_band_shadow_takes_the_propeller_optical_depth() -> None:
    """A propeller lobe that thins the ringlet thins its shadow on the planet too.

    The leading lobe sits 0.5 px outward of the moonlet at radius 32 and 5 deg ahead of
    it.  At the lobe's center the contrast of -0.8 leaves 0.2 of the ringlet's optical
    depth of 0.5; the other lobe adds a disturbance of 5e-5 there.
    """
    moonlet = {
        'a_px': 32.0,
        'lam_deg': 40.0,
        'amplitude': 0.0,
        'propeller': {'length_deg': 10.0, 'width_px': 0.5, 'contrast': -0.8},
    }
    caster, _ = _band_caster(
        opening_deg_obs=30.0, illumination=180.0, phase=60.0, moonlets=[moonlet]
    )
    tau = caster.field.tau(np.array([32.5]), np.array([math.radians(45.0)]))
    assert float(tau[0]) == pytest.approx(0.1, abs=1e-4)


def _meridian_transmission() -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """The sunlight reaching the visible face along the meridian toward the Sun.

    The ring pole faces the observer and the Sun stands 30 deg below the plane, so along
    the meridian toward the Sun a surface point at latitude phi sends its ray to radius
    R (cos phi + sin phi cot 30 deg) in the plane.

    Returns:
        The transmission at each sampled point, the radius predicted for its ray, and
        the band.
    """
    caster, band = _band_caster(opening_deg_obs=90.0, illumination=180.0, phase=120.0)
    latitude = np.radians(np.linspace(1.0, 55.0, 541))
    across = 20.0 * np.cos(latitude)
    dp = across * math.cos(caster.sun.longitude)
    dq = across * math.sin(caster.sun.longitude)
    transmission = caster.transmission(-dq[:, np.newaxis], dp[:, np.newaxis])[:, 0]
    predicted = 20.0 * (np.cos(latitude) + np.sin(latitude) / math.tan(math.radians(30.0)))
    return transmission, predicted, band


def test_band_shadow_covers_the_latitudes_whose_rays_cross_the_band() -> None:
    """Every surface point whose Sun ray crosses the ringlet is dimmed."""
    transmission, predicted, band = _meridian_transmission()
    inside = (predicted > band['inner'] + 0.5) & (predicted < band['outer'] - 0.5)
    assert bool(np.all(transmission[inside] < 0.999))


def test_band_shadow_spares_the_latitudes_whose_rays_miss_the_band() -> None:
    """Every surface point whose Sun ray passes outside the ringlet keeps all its sunlight.

    Inside the ringlet the points lie near the limb, where one pixel spans several
    pixels of ring radius, so their footprints reach the ringlet; outside it they do not.
    """
    transmission, predicted, band = _meridian_transmission()
    outside = predicted > band['outer'] + 1.0
    assert bool(np.all(transmission[outside] == 1.0))


def test_footprints_split_in_batches_give_the_same_transmission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Splitting the shaded footprints seven at a time changes no pixel's sunlight."""
    whole, _, _ = _meridian_transmission()
    monkeypatch.setattr(shadows_module, '_FOOTPRINT_BATCH', 7)
    batched, _, _ = _meridian_transmission()
    np.testing.assert_array_equal(batched, whole)


def test_sun_in_the_ring_plane_has_exactly_zero_elevation() -> None:
    """A Sun along the node comes out of the trigonometry in the plane, not a few ulp off."""
    frame = ring_frame(RingProjection(30.0, 0.0))
    sun = ring_sun(sun_direction(illumination_angle_deg=90.0, phase_angle_deg=90.0), frame)
    assert sun.z == 0.0
    assert sun.mu0 == 0.0


def test_sun_barely_above_the_ring_plane_keeps_its_elevation() -> None:
    """A real elevation far above roundoff is not snapped to the plane."""
    frame = ring_frame(RingProjection(1e-11, 0.0))
    sun = ring_sun(sun_direction(illumination_angle_deg=0.0, phase_angle_deg=0.0), frame)
    assert sun.z == pytest.approx(math.sin(math.radians(1e-11)), rel=1e-6, abs=0.0)


@pytest.mark.parametrize('opening', [30.0, 90.0])
def test_sun_in_the_plane_is_exact_for_face_on_and_tilted_rings(opening: float) -> None:
    """Coplanar Suns snap to zero at both a tilted and a face-on opening."""
    frame = ring_frame(RingProjection(opening, 0.0))
    sun = ring_sun(sun_direction(illumination_angle_deg=90.0, phase_angle_deg=90.0), frame)
    assert sun.z == 0.0
