"""Tests for the shadows between a ring system and its planet."""

import math
from dataclasses import replace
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
    planet_view_projection,
    ring_frame,
    ring_plane_crossing,
    ring_sun,
    spheroid_sky_points,
    sun_direction,
    sun_for_ring_elevation,
)
from spindoctor.sim.shared.body_view import BodyView
from spindoctor.sim.shared.ellipsoid import project_ellipsoid
from spindoctor.sim.shared.lighting import body_light
from spindoctor.sim.shared.ring_projection import (
    RingProjection,
    ring_camera_axes,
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


def test_scene_sun_for_an_elevation_reaches_it_off_axis() -> None:
    """The scene Sun solved for a perspective view stands at the wanted elevation in that view.

    The ring is face-on to the line of sight to its center, which lies off the optical
    axis.  Its pole is therefore tilted from the optical axis.
    """
    view = RingProjection(90.0, 0.0, distance=500.0, axis_dv=200.0, axis_du=-150.0)
    illumination, phase = sun_for_ring_elevation(
        opening_deg_obs=90.0,
        opening_deg_sun=90.0,
        distance=500.0,
        axis_dv=200.0,
        axis_du=-150.0,
    )
    sun = ring_sun(
        sun_direction(illumination_angle_deg=illumination, phase_angle_deg=phase),
        ring_frame(view),
    )
    assert sun.elevation_deg == pytest.approx(90.0, abs=1e-9)


def test_scene_sun_for_an_elevation_reaches_it_off_axis_orthographic() -> None:
    """An orthographic solve undoes the turn made by the renderer for the center's offset.

    The renderer lights an off-axis orthographic system with the stated Sun turned to the
    system's center (:func:`body_light`).  The solved Sun, once turned, must stand at the
    wanted elevation.  The center lies 0.06 radians below the optical axis.
    """
    illumination, phase = sun_for_ring_elevation(
        opening_deg_obs=2.0,
        opening_deg_sun=2.0,
        axis_dv=1000.0,
        rad_per_px=0.00006,
    )
    turned_illumination, turned_phase = body_light(
        illumination, phase, offset_v_px=1000.0, offset_u_px=0.0, rad_per_px=0.00006
    )
    sun = ring_sun(
        sun_direction(illumination_angle_deg=turned_illumination, phase_angle_deg=turned_phase),
        ring_frame(RingProjection(2.0, 0.0)),
    )
    assert sun.elevation_deg == pytest.approx(2.0, abs=1e-9)


def test_off_axis_orthographic_solve_keeps_an_attainable_optical_axis_phase() -> None:
    """An attainable phase angle at the optical axis comes back as asked, off the axis.

    The center lies 0.1 radians off the optical axis.  The opening angle and the Sun's
    elevation are both 30 degrees, and the 40 degrees asked for lies inside the range they
    allow.  The solve returns 40 degrees, and the Sun, once turned to the center, stands
    at the wanted elevation.
    """
    illumination, phase = sun_for_ring_elevation(
        opening_deg_obs=30.0,
        opening_deg_sun=30.0,
        phase_angle_deg=40.0,
        axis_du=1000.0,
        rad_per_px=0.0001,
    )
    turned_illumination, turned_phase = body_light(
        illumination, phase, offset_v_px=0.0, offset_u_px=1000.0, rad_per_px=0.0001
    )
    sun = ring_sun(
        sun_direction(illumination_angle_deg=turned_illumination, phase_angle_deg=turned_phase),
        ring_frame(RingProjection(30.0, 0.0)),
    )
    assert phase == pytest.approx(40.0, abs=1e-9)
    assert sun.elevation_deg == pytest.approx(30.0, abs=1e-9)


def test_a_sun_20_degrees_up_shadows_one_stretch_of_the_a_rings_middle_radius() -> None:
    """Saturn's shadow covers about 40 degrees of the A ring's middle radius, on the far side.

    The Sun stands 20 degrees above the ring plane at an 8 degree phase angle from a view 28
    degrees above it.  The shadow lies on the side of the planet away from the Sun.  The
    ring longitudes toward the Sun and toward the observer stay lit.
    """
    sun = ring_sun(
        sun_direction(illumination_angle_deg=160.0, phase_angle_deg=8.0),
        ring_frame(RingProjection(28.0, 20.0)),
    )
    longitudes = np.radians(np.arange(0.0, 360.0, 1.0))
    shaded = (
        planet_shadow_function(
            np.full_like(longitudes, 129410.0), longitudes, sun=sun, planet=_SPHERE
        )
        < 0.0
    )
    anti_sun = np.degrees(sun.longitude) + 180.0
    away = np.abs((np.degrees(longitudes) - anti_sun + 180.0) % 360.0 - 180.0)
    assert int(shaded.sum()) == pytest.approx(40, abs=2)
    assert bool(np.all(away[shaded] < 21.0))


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


def test_an_orthographic_planet_view_finds_the_surface_along_parallel_lines() -> None:
    """A planet drawn orthographically meets a pixel exactly where the drawn disc covers it."""
    planet = Spheroid(equatorial_radius=40.0, polar_radius=40.0)
    dv, du = np.meshgrid(np.arange(-50.0, 51.0), np.arange(-50.0, 51.0), indexing='ij')
    _, _, _, hit = spheroid_sky_points(dv, du, projection=RingProjection(25.0, 30.0), planet=planet)
    np.testing.assert_array_equal(hit, dv * dv + du * du <= 40.0 * 40.0)


def test_a_perspective_planet_view_meets_the_surface_where_the_drawn_body_is() -> None:
    """The planet's surface under a pixel is on the silhouette the body renderer draws.

    The camera is 90 px from the planet and its center is well off the optical axis.  The
    lines of sight over the planet then differ plainly from parallel ones.  The body
    renderer draws the same sphere through the same camera.
    """
    planet = Spheroid(equatorial_radius=40.0, polar_radius=40.0)
    view = RingProjection(25.0, 30.0, distance=90.0, axis_dv=40.0, axis_du=-10.0)
    dv, du = np.meshgrid(np.arange(-50.0, 51.0), np.arange(-50.0, 51.0), indexing='ij')
    _, _, _, hit = spheroid_sky_points(dv, du, projection=view, planet=planet)
    drawn = project_ellipsoid(
        (101, 101),
        (50.5, 50.5),
        40.0,
        semi_b_px=40.0,
        semi_c_px=40.0,
        view=BodyView(90.0, 40.0, -10.0),
    )
    np.testing.assert_array_equal(hit, drawn.ellipse_dist_sq < 1.0)


def test_the_caster_looks_at_the_planet_through_the_planets_own_view() -> None:
    """The caster's planet view is perspective when the planet is drawn in perspective."""
    caster, _, _ = _perspective_band()
    assert caster.planet_projection.perspective


def test_the_caster_meets_an_oblate_planet_off_axis_where_the_body_renderer_draws_it() -> None:
    """An oblate planet far off the optical axis has the silhouette the body renderer draws.

    The body renderer lifts the planet's pole onto the plane across its line of sight, and
    a ring view lifts the line of nodes.  With the planet 224 px off the axis of a 1000 px
    camera, a pole tilted 20 degrees toward the observer and a 45 degree node, the two
    differ off the axis.  The planet's view must follow the body's orientation.
    """
    size = 801
    view = BodyView(1000.0, 100.0, 200.0)
    planet = RingPlanet(
        name='P',
        shape=Spheroid(equatorial_radius=300.0, polar_radius=200.0),
        view=view,
        rotation_z_deg=135.0,
        sub_observer_lat_deg=20.0,
    )
    drawn = project_ellipsoid(
        (size, size),
        (size / 2, size / 2),
        200.0,
        semi_b_px=300.0,
        semi_c_px=300.0,
        rotation_z=math.radians(135.0),
        sub_observer_lat=math.radians(20.0),
        view=view,
    )
    dv, du = np.meshgrid(
        np.arange(size) + 0.5 - size / 2, np.arange(size) + 0.5 - size / 2, indexing='ij'
    )
    projection = planet_view_projection(planet, rings=RingProjection(20.0, 45.0))
    _, _, _, hit = spheroid_sky_points(dv, du, projection=projection, planet=planet.shape)
    assert int(np.count_nonzero(hit != (drawn.ellipse_dist_sq < 1.0))) == 0


def test_the_caster_looks_at_an_orthographic_planet_along_parallel_lines() -> None:
    """A planet drawn orthographically is seen along parallel lines, whatever the rings' view."""
    caster, _ = _band_caster(opening_deg_obs=30.0, illumination=0.0, phase=40.0)
    assert not caster.planet_projection.perspective


def test_sun_behind_the_observer_stands_at_the_opening_angle_off_the_optical_axis() -> None:
    """A Sun behind the observer stands at the opening angle in a perspective view.

    The Sun lies along the direction from the ring center to the camera.  Its illumination
    and phase angles are those of that direction in the camera frame, where a perspective
    view reads them.  Its elevation then equals the opening angle toward the observer,
    whatever the ring center's offset from the optical axis.
    """
    view = RingProjection(30.0, 20.0, distance=100.0, axis_dv=15.0, axis_du=-40.0)
    norm = math.sqrt(15.0**2 + 40.0**2 + 100.0**2)
    v, u, z = -15.0 / norm, 40.0 / norm, 100.0 / norm
    sun = ring_sun(
        sun_direction(
            illumination_angle_deg=math.degrees(math.atan2(u, -v)),
            phase_angle_deg=math.degrees(math.acos(z)),
        ),
        ring_frame(view),
    )
    assert sun.elevation_deg == pytest.approx(30.0, abs=1e-9)


def test_a_perspective_ring_takes_the_sun_along_the_axes_its_sight_rays_use() -> None:
    """A perspective view reads the Sun's elevation along the ring pole of its sight rays.

    Far off the optical axis and with an oblique node, these axes differ from the shortest
    turn of the camera frame onto the line of sight to the center.  This Sun stands 5
    degrees above the ring plane along the axes used by the sight rays.  Turned to the
    center as a body's Sun is, it would stand 3 degrees below the plane.
    """
    view = RingProjection(10.0, -45.0, distance=1.0e4, axis_dv=0.0, axis_du=1.0e4)
    sun = ring_sun(
        sun_direction(illumination_angle_deg=180.0, phase_angle_deg=45.0), ring_frame(view)
    )
    assert sun.z == pytest.approx(0.0868, abs=1e-4)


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
        'width_km': band['outer'] - band['inner'],
        'orbit': {'a_km': band['inner']},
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


def _perspective_band(
    *, planet_in_perspective: bool = True, **keys: Any
) -> tuple[RingShadowCaster, RingProjection, dict[str, float]]:
    """Render a wide band around the planet in a perspective view and return its caster.

    The camera is 90 px from the ring center, which sits 12 px right of and 6 px below the
    optical axis, so that the lines of sight over the planet differ plainly from parallel
    ones.
    """
    planet, _ = _band_planet()
    planet = replace(
        planet,
        view=BodyView(90.0, 6.0, -12.0) if planet_in_perspective else None,
        rotation_z_deg=160.0,
        sub_observer_lat_deg=35.0,
    )
    band = {'inner': 28.0, 'outer': 46.0, 'tau': 0.5}
    view = RingProjection(35.0, 20.0, distance=90.0, axis_dv=6.0, axis_du=-12.0)
    feature = {
        'kind': 'ringlet',
        'tau': band['tau'],
        'width_km': band['outer'] - band['inner'],
        'orbit': {'a_km': band['inner']},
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


def test_rings_shadow_on_the_planet_follows_the_drawn_surface() -> None:
    """Each planet pixel's sunlight is that of the ring-plane point its Sun ray crosses.

    The surface point is the one drawn under the pixel, and the Sun's ray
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
    _, ahead = ring_sight_rays(dv, du, projection=RingProjection(35.0, 20.0))
    facing = -(x * ahead[0] + y * ahead[1] + z * ahead[2]) / (
        20.0 * np.sqrt(sum(c * c for c in ahead))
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


def test_a_fine_pixel_takes_the_shadow_edge_over_its_own_width() -> None:
    """Pixels a quarter of a render pixel wide blend the band's edge over a quarter of the width.

    The quarter-pixel centers lie on the render grid's half-integer offsets divided by four.
    A pixel is blended when its footprint reaches an edge of the band, so the quarter-width
    footprint blends about a quarter as many pixels as the full one.  Measured here as 573
    against 2,317 pixels of the 57,600 on the grid.
    """
    caster, _view, _band = _perspective_band()
    fine = (np.arange(-30.0 * 4, 30.0 * 4) + 0.5) / 4.0
    dv, du = np.meshgrid(fine, fine, indexing='ij')
    full = caster.transmission(dv, du)
    quarter = caster.transmission(dv, du, width=0.25)
    dark = math.exp(-0.5 / caster.sun.mu0)

    def blended(shadow: np.ndarray) -> int:
        return int(np.sum((shadow > dark + 1e-9) & (shadow < 1.0 - 1e-9)))

    assert blended(quarter) * 3 < blended(full)


def _crossing_radius_in_camera_space(
    caster: RingShadowCaster, dv: np.ndarray, du: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The radius where each planet pixel's Sun ray crosses the ring plane, in camera space.

    The surface point, the Sun, and the ring plane's pole are each turned into camera space
    through the axes of the frame they are stated in.  The crossing is
    then found there, with no change of frame between the planet's and the rings'.

    Parameters:
        caster: The shadow caster.
        dv: Pixel offsets from the planet's center along ``v``.
        du: The same pixels' offsets along ``u``.

    Returns:
        The crossing radius and whether the pixel's ray crosses the plane toward the Sun.
    """
    x, y, z, _hit = spheroid_sky_points(
        dv, du, projection=caster.planet_projection, planet=caster.planet
    )
    planet_axes = np.array(ring_camera_axes(caster.planet_projection))
    ring_axes = np.array(ring_camera_axes(caster.projection))
    point = np.stack([x, y, z], axis=-1) @ planet_axes
    sun = np.array([caster.sun.x, caster.sun.y, caster.sun.z]) @ ring_axes
    pole = ring_axes[2]
    height = point @ pole
    toward = sun @ pole
    crosses = height * toward < 0.0
    cross = point + (-height / toward)[..., np.newaxis] * sun
    in_plane = cross - (cross @ pole)[..., np.newaxis] * pole
    return np.linalg.norm(in_plane, axis=-1), crosses


def _far_off_axis_caster() -> tuple[RingShadowCaster, dict[str, float]]:
    """The caster of a planet 30 px below and 45 px left of the optical axis at focal length 90.

    The planet's node angle there is 56.7 degrees.  The rings' is 20.
    """
    caster, _view, band = _perspective_band()
    planet, _ = _band_planet()
    planet = replace(
        planet,
        view=BodyView(90.0, 30.0, -45.0),
        rotation_z_deg=120.0,
        sub_observer_lat_deg=35.0,
    )
    rings = RingProjection(35.0, 20.0, distance=90.0, axis_dv=30.0, axis_du=-45.0)
    return (
        replace(
            caster, projection=rings, planet_projection=planet_view_projection(planet, rings=rings)
        ),
        band,
    )


def test_rings_shadow_lands_on_the_drawn_planet_in_perspective() -> None:
    """The shadow on an off-axis planet is the one cast on the surface the renderer draws.

    The planet's surface points are in its own view's frame, whose node angle differs from
    the rings' off the optical axis.  The radius where each pixel's Sun ray crosses the
    ring plane, found in camera space with no change of frame, decides whether the pixel is
    dimmed.  Pixels clear of the band's edges are dimmed to ``exp(-tau / mu0)`` or not at all.
    """
    caster, band = _far_off_axis_caster()
    dv, du = np.meshgrid(np.arange(-30.0, 30.0), np.arange(-30.0, 30.0), indexing='ij')
    shadow = caster.transmission(dv, du)
    # A pixel counts when its center and the middles of its four sides cross on one side of
    # the band's edges and its footprint is short, so that the pixel does not blend them.
    radii, crossings = zip(
        *(
            _crossing_radius_in_camera_space(caster, dv + step_v, du + step_u)
            for step_v, step_u in ((0, 0), (0.5, 0), (-0.5, 0), (0, 0.5), (0, -0.5))
        ),
        strict=True,
    )
    low, high = np.min(radii, axis=0), np.max(radii, axis=0)
    crosses = np.all(crossings, axis=0) & (high - low < 2.0)
    hit = spheroid_sky_points(dv, du, projection=caster.planet_projection, planet=caster.planet)[3]
    inside = hit & crosses & (low > band['inner'] + 1.0) & (high < band['outer'] - 1.0)
    outside = hit & crosses & ((high < band['inner'] - 1.0) | (low > band['outer'] + 1.0))
    assert inside.sum() > 20
    assert outside.sum() > 20
    # Without the change of frame, some of these pixels would cross the plane at the other
    # side of an edge.
    x, y, z, _ = spheroid_sky_points(
        dv, du, projection=caster.planet_projection, planet=caster.planet
    )
    unturned, _, _ = ring_plane_crossing(x, y, z, sun=caster.sun)
    moved = hit & crosses & (radii[0] > band['inner'] + 0.5) & (radii[0] < band['outer'] - 0.5)
    moved &= (unturned < band['inner']) | (unturned > band['outer'])
    assert moved.sum() > 10
    assert float(np.mean(shadow[moved] < 0.9)) > 0.9
    np.testing.assert_allclose(shadow[inside], math.exp(-band['tau'] / caster.sun.mu0), rtol=1e-6)
    np.testing.assert_array_equal(shadow[outside], 1.0)


def test_the_planet_frame_is_turned_into_the_rings_frame_off_axis() -> None:
    """Off the optical axis the planet's node angle differs, and a point keeps its position."""
    caster, _view, _band = _perspective_band()
    point = (np.array([10.0]), np.array([-4.0]), np.array([7.0]))
    turned = np.stack(caster.to_ring_frame(*point), axis=-1)[0]
    camera = np.array([10.0, -4.0, 7.0]) @ np.array(ring_camera_axes(caster.planet_projection))
    assert caster.planet_projection.node_deg != caster.projection.node_deg
    assert np.array(ring_camera_axes(caster.projection)) @ camera == pytest.approx(turned)


def test_the_planet_frame_is_the_rings_frame_when_the_planet_has_the_rings_view() -> None:
    """A planet drawn in the rings' own view needs no change of frame."""
    caster, _view, _band = _perspective_band()
    same = replace(caster, planet_projection=caster.projection)
    x = np.array([1.0])
    assert same.to_ring_frame(x, x, x)[0] is x


def test_the_frame_of_an_orthographic_planet_is_turned_into_that_of_off_axis_rings() -> None:
    """Off the optical axis, perspective rings lift the node, so an orthographic planet turns."""
    caster, _view, _band = _perspective_band(planet_in_perspective=False)
    x = np.array([1.0])
    turned = np.stack(caster.to_ring_frame(x, 0.0 * x, 0.0 * x), axis=-1)[0]
    assert turned[0] < 1.0
    assert float(np.linalg.norm(turned)) == pytest.approx(1.0)


def test_planet_shadow_on_the_rings_in_perspective_leaves_every_pixel_finite() -> None:
    """A perspective view whose frame reaches the plane's horizon still renders the shadow.

    Pixels above the horizon map to an infinite radius, which the shadow's gradient must
    not turn into a missing value.
    """
    planet, band = _band_planet()
    feature = {
        'kind': 'ringlet',
        'tau': band['tau'],
        'width_km': band['outer'] - band['inner'],
        'orbit': {'a_km': band['inner']},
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
        'a_km': 32.0,
        'lam_deg': 40.0,
        'amplitude': 0.0,
        'propeller': {'length_deg': 10.0, 'width_km': 0.5, 'contrast': -0.8},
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


def test_an_orthographic_planet_under_perspective_rings_is_seen_along_parallel_lines() -> None:
    """The planet's lines of sight follow the planet's own view, not the rings' view.

    The rings are drawn in perspective and the planet orthographically.  Every pixel's line
    over the planet has one direction, and the rings shade the planet.
    """
    caster, _view, _band = _perspective_band(planet_in_perspective=False)
    dv, du = np.meshgrid(np.arange(-30.0, 30.0), np.arange(-30.0, 30.0), indexing='ij')
    assert caster.projection.perspective
    assert not caster.planet_projection.perspective
    _origin, direction = ring_sight_rays(dv, du, projection=caster.planet_projection)
    for component in direction:
        assert float(np.ptp(component)) == 0.0
    assert float(caster.transmission(dv, du).min()) < 0.9
